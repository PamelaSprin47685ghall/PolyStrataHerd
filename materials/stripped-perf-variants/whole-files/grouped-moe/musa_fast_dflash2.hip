#ifndef HERD_MUSA_FAST_DFLASH2_HIP
#define HERD_MUSA_FAST_DFLASH2_HIP

#include "musa_fast_dflash2.hpp"

#if defined(__MUSA_BUILD__)

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "herd_musa_fast_math.cuh"
#include <strata/kernels/native_mmvq.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace herd::grouped_moe {
namespace {

constexpr int kFastDf2TopBlocks = 64;
constexpr int kFastDf2TopPartThreads = 32;
constexpr int kFastDf2TopCands = kFastDf2TopBlocks * 16;
constexpr int kFastDf2TopPart256Threads = 256;
constexpr int kFastDf2TopB16Blocks = 16;
constexpr int kFastDf2TopB16Cands = kFastDf2TopB16Blocks * 16;

// ---------------------------------------------------------------------------
// Minimal JSON parser (config.json + safetensors header)
// ---------------------------------------------------------------------------
struct FastDf2JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;
    int64_t i64 = 0;
    std::string str;
    std::vector<FastDf2JsonVal> arr;
    std::unordered_map<std::string, FastDf2JsonVal> obj;
    const FastDf2JsonVal* get(const std::string& key) const {
        if (type != kObj) return nullptr;
        const auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }
};

struct FastDf2JsonParser {
    const std::string& s;
    size_t i = 0;
    explicit FastDf2JsonParser(const std::string& text) : s(text) {}

    void skip_ws() {
        while (i < s.size()) {
            const unsigned char c = static_cast<unsigned char>(s[i]);
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++i;
                continue;
            }
            break;
        }
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        out.clear();
        while (i < s.size()) {
            const char c = s[i++];
            if (c == '"') return true;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (i >= s.size()) return false;
            const char e = s[i++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (i + 4 > s.size()) return false;
                    unsigned cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        const char h = s[i++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= static_cast<unsigned>(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
                        else return false;
                    }
                    if (cp < 0x80u) {
                        out.push_back(static_cast<char>(cp));
                    } else if (cp < 0x800u) {
                        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    } else {
                        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    }
                    break;
                }
                default: return false;
            }
        }
        return false;
    }

    bool parse_number(FastDf2JsonVal& out) {
        skip_ws();
        const size_t start = i;
        if (i < s.size() && s[i] == '-') ++i;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        bool is_float = false;
        if (i < s.size() && s[i] == '.') {
            is_float = true;
            ++i;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        }
        if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
            is_float = true;
            ++i;
            if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        }
        if (i == start) return false;
        const std::string tok = s.substr(start, i - start);
        out.type = FastDf2JsonVal::kNum;
        out.num = std::strtod(tok.c_str(), nullptr);
        out.i64 = is_float ? static_cast<int64_t>(out.num) : static_cast<int64_t>(std::strtoll(tok.c_str(), nullptr, 10));
        return true;
    }

    bool parse_value(FastDf2JsonVal& out, std::string& err) {
        skip_ws();
        if (i >= s.size()) {
            err = "unexpected end of JSON";
            return false;
        }
        const char c = s[i];
        if (c == '{') {
            ++i;
            out.type = FastDf2JsonVal::kObj;
            skip_ws();
            if (i < s.size() && s[i] == '}') {
                ++i;
                return true;
            }
            while (true) {
                std::string key;
                if (!parse_string(key)) {
                    err = "JSON object key expected";
                    return false;
                }
                skip_ws();
                if (i >= s.size() || s[i] != ':') {
                    err = "JSON ':' expected";
                    return false;
                }
                ++i;
                FastDf2JsonVal val;
                if (!parse_value(val, err)) return false;
                out.obj.emplace(std::move(key), std::move(val));
                skip_ws();
                if (i < s.size() && s[i] == ',') {
                    ++i;
                    continue;
                }
                if (i < s.size() && s[i] == '}') {
                    ++i;
                    return true;
                }
                err = "JSON ',' or '}' expected";
                return false;
            }
        }
        if (c == '[') {
            ++i;
            out.type = FastDf2JsonVal::kArr;
            skip_ws();
            if (i < s.size() && s[i] == ']') {
                ++i;
                return true;
            }
            while (true) {
                FastDf2JsonVal val;
                if (!parse_value(val, err)) return false;
                out.arr.push_back(std::move(val));
                skip_ws();
                if (i < s.size() && s[i] == ',') {
                    ++i;
                    continue;
                }
                if (i < s.size() && s[i] == ']') {
                    ++i;
                    return true;
                }
                err = "JSON ',' or ']' expected";
                return false;
            }
        }
        if (c == '"') {
            out.type = FastDf2JsonVal::kStr;
            return parse_string(out.str);
        }
        if (s.compare(i, 4, "true") == 0) {
            i += 4;
            out.type = FastDf2JsonVal::kBool;
            out.b = true;
            return true;
        }
        if (s.compare(i, 5, "false") == 0) {
            i += 5;
            out.type = FastDf2JsonVal::kBool;
            out.b = false;
            return true;
        }
        if (s.compare(i, 4, "null") == 0) {
            i += 4;
            out.type = FastDf2JsonVal::kNull;
            return true;
        }
        return parse_number(out);
    }

    bool parse(FastDf2JsonVal& out, std::string& err) {
        if (!parse_value(out, err)) return false;
        skip_ws();
        if (i != s.size()) {
            err = "trailing characters after JSON value";
            return false;
        }
        return true;
    }
};

struct FastDf2SafeTensorEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t begin = 0;
    uint64_t end = 0;
    int64_t elements() const {
        int64_t n = 1;
        for (size_t k = 0; k < shape.size(); ++k) n *= shape[k];
        return n;
    }
};

struct FastDf2SafeTensors {
    std::ifstream file;
    uint64_t data_off = 0;
    std::unordered_map<std::string, FastDf2SafeTensorEntry> entries;

    bool open(const std::string& path, std::string& err) {
        file.open(path, std::ios::binary);
        if (!file) {
            err = "MusaFastDflash2: cannot open " + path;
            return false;
        }
        uint64_t header_len = 0;
        file.read(reinterpret_cast<char*>(&header_len), 8);
        if (!file || header_len == 0 || header_len > (uint64_t(1) << 30)) {
            err = "MusaFastDflash2: bad safetensors header length";
            return false;
        }
        std::string header(static_cast<size_t>(header_len), '\0');
        file.read(header.data(), static_cast<std::streamsize>(header_len));
        if (!file) {
            err = "MusaFastDflash2: truncated safetensors header";
            return false;
        }
        FastDf2JsonVal root;
        std::string jerr;
        if (!FastDf2JsonParser(header).parse(root, jerr) || root.type != FastDf2JsonVal::kObj) {
            err = "MusaFastDflash2: malformed safetensors header (" + jerr + ")";
            return false;
        }
        data_off = 8u + header_len;
        entries.clear();
        for (const auto& kv : root.obj) {
            if (kv.first == "__metadata__") continue;
            const FastDf2JsonVal& v = kv.second;
            if (v.type != FastDf2JsonVal::kObj) continue;
            const FastDf2JsonVal* dt = v.get("dtype");
            const FastDf2JsonVal* sh = v.get("shape");
            const FastDf2JsonVal* of = v.get("data_offsets");
            if (!dt || dt->type != FastDf2JsonVal::kStr || !sh || sh->type != FastDf2JsonVal::kArr ||
                !of || of->type != FastDf2JsonVal::kArr || of->arr.size() != 2) {
                err = "MusaFastDflash2: malformed safetensors entry " + kv.first;
                return false;
            }
            FastDf2SafeTensorEntry e;
            e.dtype = dt->str;
            for (size_t k = 0; k < sh->arr.size(); ++k) {
                if (sh->arr[k].type != FastDf2JsonVal::kNum) {
                    err = "MusaFastDflash2: bad shape for " + kv.first;
                    return false;
                }
                e.shape.push_back(sh->arr[k].i64);
            }
            if (of->arr[0].type != FastDf2JsonVal::kNum || of->arr[1].type != FastDf2JsonVal::kNum) {
                err = "MusaFastDflash2: bad data_offsets for " + kv.first;
                return false;
            }
            e.begin = static_cast<uint64_t>(of->arr[0].i64);
            e.end = static_cast<uint64_t>(of->arr[1].i64);
            if (e.end < e.begin) {
                err = "MusaFastDflash2: reversed offsets for " + kv.first;
                return false;
            }
            entries.emplace(kv.first, std::move(e));
        }
        return true;
    }

    const FastDf2SafeTensorEntry* find(const std::string& name) const {
        const auto it = entries.find(name);
        return it == entries.end() ? nullptr : &it->second;
    }

    bool read_into(const FastDf2SafeTensorEntry& e, std::vector<uint8_t>& buf, std::string& err) {
        const uint64_t nbytes = e.end - e.begin;
        buf.resize(static_cast<size_t>(nbytes));
        file.clear();
        file.seekg(static_cast<std::streamoff>(data_off + e.begin), std::ios::beg);
        if (!file) {
            err = "MusaFastDflash2: seek failed in safetensors";
            return false;
        }
        if (nbytes > 0) file.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(nbytes));
        if (!file) {
            err = "MusaFastDflash2: read failed in safetensors";
            return false;
        }
        return true;
    }
};

bool fast_df2_bytes_to_f32(const std::vector<uint8_t>& raw, const std::string& dtype, int64_t elements,
                           std::vector<float>& out, std::string& err) {
    if (elements < 0) {
        err = "MusaFastDflash2: negative element count";
        return false;
    }
    const size_t n = static_cast<size_t>(elements);
    if (dtype == "F32") {
        if (raw.size() != n * 4u) {
            err = "MusaFastDflash2: F32 byte size mismatch";
            return false;
        }
        out.resize(n);
        if (n > 0) std::memcpy(out.data(), raw.data(), n * sizeof(float));
        return true;
    }
    if (dtype == "BF16") {
        if (raw.size() != n * 2u) {
            err = "MusaFastDflash2: BF16 byte size mismatch";
            return false;
        }
        out.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const uint16_t h = static_cast<uint16_t>(raw[2u * i]) |
                               static_cast<uint16_t>(static_cast<uint16_t>(raw[2u * i + 1u]) << 8);
            const uint32_t u = static_cast<uint32_t>(h) << 16;
            float f;
            std::memcpy(&f, &u, sizeof(float));
            out[i] = f;
        }
        return true;
    }
    err = "MusaFastDflash2: unsupported tensor dtype " + dtype;
    return false;
}

// ---------------------------------------------------------------------------
// MUSA device kernels: all strictly tree-reduction in shared memory (0 cluster
// shuffle mutex tax) and zero large thread-local arrays.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float fast_df2_expf(float x) {
#if defined(__MUSA_ARCH__)
    return herd::musa_math::expf_fast(x);
#else
    return expf(x);
#endif
}

__device__ __forceinline__ float fast_df2_sigmoidf(float x) {
#if defined(__MUSA_ARCH__)
    return herd::musa_math::sigmoidf_fast(x);
#else
    return 1.0f / (1.0f + expf(-x));
#endif
}

__device__ __forceinline__ float fast_df2_rsqrtf(float x) {
#if defined(__MUSA_ARCH__)
    return herd::musa_math::rsqrtf_fast(x);
#else
    return rsqrtf(x);
#endif
}

__device__ __forceinline__ uint32_t fast_df2_pack4_u8(float4 v, float inv, bool nz, uint32_t& lsum) {
    if (!nz) {
        lsum += 512u;
        return 0x80808080u;
    }
    int q0 = __float2int_rn(v.x * inv);
    q0 = (q0 < -127) ? -127 : ((q0 > 127) ? 127 : q0);
    int q1 = __float2int_rn(v.y * inv);
    q1 = (q1 < -127) ? -127 : ((q1 > 127) ? 127 : q1);
    int q2 = __float2int_rn(v.z * inv);
    q2 = (q2 < -127) ? -127 : ((q2 > 127) ? 127 : q2);
    int q3 = __float2int_rn(v.w * inv);
    q3 = (q3 < -127) ? -127 : ((q3 > 127) ? 127 : q3);
    const uint32_t u0 = static_cast<uint32_t>(q0 + 128);
    const uint32_t u1 = static_cast<uint32_t>(q1 + 128);
    const uint32_t u2 = static_cast<uint32_t>(q2 + 128);
    const uint32_t u3 = static_cast<uint32_t>(q3 + 128);
    lsum += u0 + u1 + u2 + u3;
    return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
}

__device__ __forceinline__ float fast_df2_block_sum_f_256(float v, float* s_red, float* s_w, int tid) {
    s_red[tid] = v;
    __syncthreads();
    if (tid < 32) {
        const float a0 = (s_red[tid] + s_red[tid + 32]) + (s_red[tid + 64] + s_red[tid + 96]);
        const float a1 = (s_red[tid + 128] + s_red[tid + 160]) + (s_red[tid + 192] + s_red[tid + 224]);
        s_red[tid] = a0 + a1;
    }
    __syncthreads();
    if (tid < 8) {
        s_w[tid] = (s_red[tid] + s_red[tid + 8]) + (s_red[tid + 16] + s_red[tid + 24]);
    }
    __syncthreads();
    return ((s_w[0] + s_w[1]) + (s_w[2] + s_w[3])) + ((s_w[4] + s_w[5]) + (s_w[6] + s_w[7]));
}

__device__ __forceinline__ float fast_df2_block_max_f_256(float v, float* s_red, float* s_w, int tid) {
    s_red[tid] = v;
    __syncthreads();
    if (tid < 32) {
        const float m0 = fmaxf(fmaxf(s_red[tid], s_red[tid + 32]), fmaxf(s_red[tid + 64], s_red[tid + 96]));
        const float m1 = fmaxf(fmaxf(s_red[tid + 128], s_red[tid + 160]), fmaxf(s_red[tid + 192], s_red[tid + 224]));
        s_red[tid] = fmaxf(m0, m1);
    }
    __syncthreads();
    if (tid < 8) {
        s_w[tid] = fmaxf(fmaxf(s_red[tid], s_red[tid + 8]), fmaxf(s_red[tid + 16], s_red[tid + 24]));
    }
    __syncthreads();
    return fmaxf(fmaxf(fmaxf(s_w[0], s_w[1]), fmaxf(s_w[2], s_w[3])),
                 fmaxf(fmaxf(s_w[4], s_w[5]), fmaxf(s_w[6], s_w[7])));
}

__device__ __forceinline__ uint32_t fast_df2_block_sum_u_256(uint32_t v, uint32_t* s_red, uint32_t* s_w, int tid) {
    s_red[tid] = v;
    __syncthreads();
    if (tid < 32) {
        const uint32_t a0 = (s_red[tid] + s_red[tid + 32]) + (s_red[tid + 64] + s_red[tid + 96]);
        const uint32_t a1 = (s_red[tid + 128] + s_red[tid + 160]) + (s_red[tid + 192] + s_red[tid + 224]);
        s_red[tid] = a0 + a1;
    }
    __syncthreads();
    if (tid < 8) {
        s_w[tid] = (s_red[tid] + s_red[tid + 8]) + (s_red[tid + 16] + s_red[tid + 24]);
    }
    __syncthreads();
    return ((s_w[0] + s_w[1]) + (s_w[2] + s_w[3])) + ((s_w[4] + s_w[5]) + (s_w[6] + s_w[7]));
}

__device__ __forceinline__ bool fast_df2_better_cand(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__global__ void __launch_bounds__(256, 4)
fast_df2_rms_norm_kernel(const float* __restrict__ h, const float* __restrict__ gamma, float* __restrict__ xn,
                         int n, float eps) {
    const int r = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    __shared__ float s_red[256];
    const float* xr = h + (size_t)r * (size_t)n;
    float ss = 0.0f;
    for (int i = tid; i < n; i += 256) {
        const float v = xr[i];
        ss = fmaf(v, v, ss);
    }
    s_red[tid] = ss;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) s_red[tid] += s_red[tid + st];
        __syncthreads();
    }
    const float scale = fast_df2_rsqrtf(s_red[0] / (float)n + eps);
    float* yr = xn + (size_t)r * (size_t)n;
    for (int i = tid; i < n; i += 256) {
        yr[i] = xr[i] * scale * gamma[i];
    }
}

__global__ void __launch_bounds__(256, 4)
fast_df2_conv_prepare_kernel(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride,
                             const float* __restrict__ base, float* __restrict__ xc, int h_dim, int group) {
    const int b = int(blockIdx.y);
    const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (c >= h_dim) return;
    const int groups = h_dim / group;
    float acc = 0.0f;
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        if (b - o < 0) continue;
        const float k = base[o * h_dim + c] + dyn[(size_t)b * (size_t)dyn_stride + (size_t)(o * groups + c / group)];
        acc = fmaf(k, x[(size_t)(b - o) * (size_t)h_dim + (size_t)c], acc);
    }
    xc[(size_t)b * (size_t)h_dim + (size_t)c] = acc;
}

__global__ void __launch_bounds__(256, 4)
fast_df2_conv_res_rms_kernel(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride,
                             const float* __restrict__ base, float* __restrict__ h,
                             const float* __restrict__ gamma, float* __restrict__ out,
                             int h_dim, int group, float eps) {
    const int b = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int groups = h_dim / group;
    const int dyn_half = dyn_stride >> 1;
    __shared__ float s_red[256];
    float ss = 0.0f;
    for (int c = tid; c < h_dim; c += 256) {
        float acc = 0.0f;
#pragma unroll
        for (int o = 0; o < 2; ++o) {
            if (b - o < 0) continue;
            const float k = base[o * h_dim + c] +
                            dyn[(size_t)b * (size_t)dyn_stride + (size_t)dyn_half + (size_t)(o * groups + c / group)];
            acc = fmaf(k, x[(size_t)(b - o) * (size_t)h_dim + (size_t)c], acc);
        }
        const float hv = h[(size_t)b * (size_t)h_dim + (size_t)c] + acc;
        h[(size_t)b * (size_t)h_dim + (size_t)c] = hv;
        ss = fmaf(hv, hv, ss);
    }
    s_red[tid] = ss;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) s_red[tid] += s_red[tid + st];
        __syncthreads();
    }
    const float scale = fast_df2_rsqrtf(s_red[0] / (float)h_dim + eps);
    for (int c = tid; c < h_dim; c += 256) {
        out[(size_t)b * (size_t)h_dim + (size_t)c] =
            h[(size_t)b * (size_t)h_dim + (size_t)c] * scale * gamma[c];
    }
}

__global__ void __launch_bounds__(256, 4)
fast_df2_swiglu_fused_kernel(const float* __restrict__ gu, float* __restrict__ out, int inter, int rows) {
    const int b = int(blockIdx.y);
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (b >= rows || i >= inter) return;
    const float* row = gu + (size_t)b * (size_t)(2 * inter);
    const float g = row[i];
    const float u = row[inter + i];
    out[(size_t)b * (size_t)inter + (size_t)i] = (g * fast_df2_sigmoidf(g)) * u;
}

// Wave X39-2: 4 fused 256T 4-Cluster 0-shfl 0-local-array Elementwise+CompactU8-Quant kernels (1,056 B SMEM).
__global__ void __launch_bounds__(256, 4)
fast_df2_rms_norm_quant_u8_kernel(const float* __restrict__ h, const float* __restrict__ gamma,
                                  float* __restrict__ xn, uint32_t* __restrict__ x_u32,
                                  float* __restrict__ x_scales, uint32_t* __restrict__ x_sums,
                                  int n, float eps) {
    if (n != 2048) return;
    const int r = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    __shared__ union { float f[256]; uint32_t u[256]; } s_red;
    __shared__ union { float f[8]; uint32_t u[8]; } s_w;
    static_assert(sizeof(s_red) + sizeof(s_w) == 1056u, "rms_norm_quant SMEM must stay 1,056 B");

    const float4* h4 = reinterpret_cast<const float4*>(h + static_cast<size_t>(r) * 2048u);
    const float4* g4 = reinterpret_cast<const float4*>(gamma);
    float4* xn4 = reinterpret_cast<float4*>(xn + static_cast<size_t>(r) * 2048u);
    uint32_t* dst = x_u32 + static_cast<size_t>(r) * 512u;

    const float4 x0 = h4[tid];
    const float4 x1 = h4[tid + 256];
    float ss = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x0.z, x0.z, x0.w * x0.w)));
    ss = fmaf(x1.x, x1.x, fmaf(x1.y, x1.y, fmaf(x1.z, x1.z, fmaf(x1.w, x1.w, ss))));
    const float tot_ss = fast_df2_block_sum_f_256(ss, s_red.f, s_w.f, tid);
    const float rms_scale = fast_df2_rsqrtf(tot_ss * (1.0f / 2048.0f) + eps);

    const float4 gm0 = g4[tid];
    const float4 gm1 = g4[tid + 256];
    const float4 y0 = make_float4(x0.x * rms_scale * gm0.x, x0.y * rms_scale * gm0.y,
                                  x0.z * rms_scale * gm0.z, x0.w * rms_scale * gm0.w);
    const float4 y1 = make_float4(x1.x * rms_scale * gm1.x, x1.y * rms_scale * gm1.y,
                                  x1.z * rms_scale * gm1.z, x1.w * rms_scale * gm1.w);
    xn4[tid] = y0;
    xn4[tid + 256] = y1;

    float amax = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
    const float row_amax = fast_df2_block_max_f_256(amax, s_red.f, s_w.f, tid);
    const bool nz = (row_amax > 0.0f);
    const float qscale = nz ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = nz ? (127.0f / row_amax) : 0.0f;

    uint32_t lsum = 0u;
    dst[tid] = fast_df2_pack4_u8(y0, qinv, nz, lsum);
    dst[tid + 256] = fast_df2_pack4_u8(y1, qinv, nz, lsum);
    const uint32_t row_sum = fast_df2_block_sum_u_256(lsum, s_red.u, s_w.u, tid);
    if (tid == 0) {
        x_scales[r] = qscale;
        x_sums[r] = row_sum;
    }
}

__global__ void __launch_bounds__(256, 4)
fast_df2_conv_prepare_quant_u8_kernel(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride,
                                      const float* __restrict__ base, uint32_t* __restrict__ x_u32,
                                      float* __restrict__ x_scales, uint32_t* __restrict__ x_sums,
                                      int h_dim, int group) {
    if (h_dim != 2048 || group != 16) return;
    const int b = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    __shared__ union { float f[256]; uint32_t u[256]; } s_red;
    __shared__ union { float f[8]; uint32_t u[8]; } s_w;
    static_assert(sizeof(s_red) + sizeof(s_w) == 1056u, "conv_prepare_quant SMEM must stay 1,056 B");

    const int idx0 = tid;
    const int idx1 = tid + 256;
    const int g0 = idx0 >> 2;
    const int g1 = idx1 >> 2;
    const float* dyn_row = dyn + static_cast<size_t>(b) * static_cast<size_t>(dyn_stride);
    const float4* base4 = reinterpret_cast<const float4*>(base);
    const float4* x4_b = reinterpret_cast<const float4*>(x + static_cast<size_t>(b) * 2048u);
    uint32_t* dst = x_u32 + static_cast<size_t>(b) * 512u;

    const float d0_0 = dyn_row[g0];
    const float d0_1 = dyn_row[g1];
    const float4 b0_0 = base4[idx0];
    const float4 b0_1 = base4[idx1];
    const float4 x0_0 = x4_b[idx0];
    const float4 x0_1 = x4_b[idx1];
    float4 v0 = make_float4(fmaf(b0_0.x + d0_0, x0_0.x, 0.0f), fmaf(b0_0.y + d0_0, x0_0.y, 0.0f),
                            fmaf(b0_0.z + d0_0, x0_0.z, 0.0f), fmaf(b0_0.w + d0_0, x0_0.w, 0.0f));
    float4 v1 = make_float4(fmaf(b0_1.x + d0_1, x0_1.x, 0.0f), fmaf(b0_1.y + d0_1, x0_1.y, 0.0f),
                            fmaf(b0_1.z + d0_1, x0_1.z, 0.0f), fmaf(b0_1.w + d0_1, x0_1.w, 0.0f));
    if (b > 0) {
        const float d1_0 = dyn_row[128 + g0];
        const float d1_1 = dyn_row[128 + g1];
        const float4 b1_0 = base4[512 + idx0];
        const float4 b1_1 = base4[512 + idx1];
        const float4* x4_bm1 = reinterpret_cast<const float4*>(x + static_cast<size_t>(b - 1) * 2048u);
        const float4 x1_0 = x4_bm1[idx0];
        const float4 x1_1 = x4_bm1[idx1];
        v0 = make_float4(fmaf(b1_0.x + d1_0, x1_0.x, v0.x), fmaf(b1_0.y + d1_0, x1_0.y, v0.y),
                         fmaf(b1_0.z + d1_0, x1_0.z, v0.z), fmaf(b1_0.w + d1_0, x1_0.w, v0.w));
        v1 = make_float4(fmaf(b1_1.x + d1_1, x1_1.x, v1.x), fmaf(b1_1.y + d1_1, x1_1.y, v1.y),
                         fmaf(b1_1.z + d1_1, x1_1.z, v1.z), fmaf(b1_1.w + d1_1, x1_1.w, v1.w));
    }

    float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    const float row_amax = fast_df2_block_max_f_256(amax, s_red.f, s_w.f, tid);
    const bool nz = (row_amax > 0.0f);
    const float qscale = nz ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = nz ? (127.0f / row_amax) : 0.0f;

    uint32_t lsum = 0u;
    dst[idx0] = fast_df2_pack4_u8(v0, qinv, nz, lsum);
    dst[idx1] = fast_df2_pack4_u8(v1, qinv, nz, lsum);
    const uint32_t row_sum = fast_df2_block_sum_u_256(lsum, s_red.u, s_w.u, tid);
    if (tid == 0) {
        x_scales[b] = qscale;
        x_sums[b] = row_sum;
    }
}

__global__ void __launch_bounds__(256, 4)
fast_df2_conv_res_rms_quant_u8_kernel(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride,
                                      const float* __restrict__ base, float* __restrict__ h,
                                      const float* __restrict__ gamma, float* __restrict__ out,
                                      uint32_t* __restrict__ x_u32, float* __restrict__ x_scales,
                                      uint32_t* __restrict__ x_sums, int h_dim, int group, float eps) {
    if (h_dim != 2048 || group != 16) return;
    const int b = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    __shared__ union { float f[256]; uint32_t u[256]; } s_red;
    __shared__ union { float f[8]; uint32_t u[8]; } s_w;
    static_assert(sizeof(s_red) + sizeof(s_w) == 1056u, "conv_res_rms_quant SMEM must stay 1,056 B");

    const int idx0 = tid;
    const int idx1 = tid + 256;
    const int g0 = idx0 >> 2;
    const int g1 = idx1 >> 2;
    const int dyn_half = dyn_stride >> 1;
    const float* dyn_row = dyn + static_cast<size_t>(b) * static_cast<size_t>(dyn_stride) +
                           static_cast<size_t>(dyn_half);
    const float4* base4 = reinterpret_cast<const float4*>(base);
    const float4* x4_b = reinterpret_cast<const float4*>(x + static_cast<size_t>(b) * 2048u);
    float4* h4_b = reinterpret_cast<float4*>(h + static_cast<size_t>(b) * 2048u);
    const float4* g4 = reinterpret_cast<const float4*>(gamma);
    float4* out4_b = reinterpret_cast<float4*>(out + static_cast<size_t>(b) * 2048u);
    uint32_t* dst = x_u32 + static_cast<size_t>(b) * 512u;

    const float d0_0 = dyn_row[g0];
    const float d0_1 = dyn_row[g1];
    const float4 b0_0 = base4[idx0];
    const float4 b0_1 = base4[idx1];
    const float4 x0_0 = x4_b[idx0];
    const float4 x0_1 = x4_b[idx1];
    float4 acc0 = make_float4(fmaf(b0_0.x + d0_0, x0_0.x, 0.0f), fmaf(b0_0.y + d0_0, x0_0.y, 0.0f),
                              fmaf(b0_0.z + d0_0, x0_0.z, 0.0f), fmaf(b0_0.w + d0_0, x0_0.w, 0.0f));
    float4 acc1 = make_float4(fmaf(b0_1.x + d0_1, x0_1.x, 0.0f), fmaf(b0_1.y + d0_1, x0_1.y, 0.0f),
                              fmaf(b0_1.z + d0_1, x0_1.z, 0.0f), fmaf(b0_1.w + d0_1, x0_1.w, 0.0f));
    if (b > 0) {
        const float d1_0 = dyn_row[128 + g0];
        const float d1_1 = dyn_row[128 + g1];
        const float4 b1_0 = base4[512 + idx0];
        const float4 b1_1 = base4[512 + idx1];
        const float4* x4_bm1 = reinterpret_cast<const float4*>(x + static_cast<size_t>(b - 1) * 2048u);
        const float4 x1_0 = x4_bm1[idx0];
        const float4 x1_1 = x4_bm1[idx1];
        acc0 = make_float4(fmaf(b1_0.x + d1_0, x1_0.x, acc0.x), fmaf(b1_0.y + d1_0, x1_0.y, acc0.y),
                           fmaf(b1_0.z + d1_0, x1_0.z, acc0.z), fmaf(b1_0.w + d1_0, x1_0.w, acc0.w));
        acc1 = make_float4(fmaf(b1_1.x + d1_1, x1_1.x, acc1.x), fmaf(b1_1.y + d1_1, x1_1.y, acc1.y),
                           fmaf(b1_1.z + d1_1, x1_1.z, acc1.z), fmaf(b1_1.w + d1_1, x1_1.w, acc1.w));
    }

    const float4 hp0 = h4_b[idx0];
    const float4 hp1 = h4_b[idx1];
    const float4 hv0 = make_float4(hp0.x + acc0.x, hp0.y + acc0.y, hp0.z + acc0.z, hp0.w + acc0.w);
    const float4 hv1 = make_float4(hp1.x + acc1.x, hp1.y + acc1.y, hp1.z + acc1.z, hp1.w + acc1.w);
    h4_b[idx0] = hv0;
    h4_b[idx1] = hv1;

    float ss = fmaf(hv0.x, hv0.x, fmaf(hv0.y, hv0.y, fmaf(hv0.z, hv0.z, hv0.w * hv0.w)));
    ss = fmaf(hv1.x, hv1.x, fmaf(hv1.y, hv1.y, fmaf(hv1.z, hv1.z, fmaf(hv1.w, hv1.w, ss))));
    const float tot_ss = fast_df2_block_sum_f_256(ss, s_red.f, s_w.f, tid);
    const float rms_scale = fast_df2_rsqrtf(tot_ss * (1.0f / 2048.0f) + eps);

    const float4 gm0 = g4[idx0];
    const float4 gm1 = g4[idx1];
    const float4 y0 = make_float4(hv0.x * rms_scale * gm0.x, hv0.y * rms_scale * gm0.y,
                                  hv0.z * rms_scale * gm0.z, hv0.w * rms_scale * gm0.w);
    const float4 y1 = make_float4(hv1.x * rms_scale * gm1.x, hv1.y * rms_scale * gm1.y,
                                  hv1.z * rms_scale * gm1.z, hv1.w * rms_scale * gm1.w);
    out4_b[idx0] = y0;
    out4_b[idx1] = y1;

    float amax = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
    const float row_amax = fast_df2_block_max_f_256(amax, s_red.f, s_w.f, tid);
    const bool nz = (row_amax > 0.0f);
    const float qscale = nz ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = nz ? (127.0f / row_amax) : 0.0f;

    uint32_t lsum = 0u;
    dst[idx0] = fast_df2_pack4_u8(y0, qinv, nz, lsum);
    dst[idx1] = fast_df2_pack4_u8(y1, qinv, nz, lsum);
    const uint32_t row_sum = fast_df2_block_sum_u_256(lsum, s_red.u, s_w.u, tid);
    if (tid == 0) {
        x_scales[b] = qscale;
        x_sums[b] = row_sum;
    }
}

__global__ void __launch_bounds__(256, 4)
fast_df2_swiglu_quant_u8_kernel(const float* __restrict__ gu, uint32_t* __restrict__ x_u32,
                                float* __restrict__ x_scales, uint32_t* __restrict__ x_sums,
                                int inter, int rows) {
    const int b = int(blockIdx.x);
    if (b >= rows || inter != 6144) return;
    const int tid = int(threadIdx.x);
    __shared__ union { float f[256]; uint32_t u[256]; } s_red;
    __shared__ union { float f[8]; uint32_t u[8]; } s_w;
    static_assert(sizeof(s_red) + sizeof(s_w) == 1056u, "swiglu_quant SMEM must stay 1,056 B");

    const float4* g4 = reinterpret_cast<const float4*>(gu + static_cast<size_t>(b) * 12288u);
    const float4* u4 = g4 + 1536;
    uint32_t* dst = x_u32 + static_cast<size_t>(b) * 1536u;

    auto silu_mul4 = [](float4 g, float4 u) -> float4 {
        return make_float4((g.x * fast_df2_sigmoidf(g.x)) * u.x,
                           (g.y * fast_df2_sigmoidf(g.y)) * u.y,
                           (g.z * fast_df2_sigmoidf(g.z)) * u.z,
                           (g.w * fast_df2_sigmoidf(g.w)) * u.w);
    };
    auto f4_amax = [](float4 v) -> float {
        return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    };

    const float4 v0 = silu_mul4(g4[tid + 0], u4[tid + 0]);
    const float4 v1 = silu_mul4(g4[tid + 256], u4[tid + 256]);
    const float4 v2 = silu_mul4(g4[tid + 512], u4[tid + 512]);
    const float4 v3 = silu_mul4(g4[tid + 768], u4[tid + 768]);
    const float4 v4 = silu_mul4(g4[tid + 1024], u4[tid + 1024]);
    const float4 v5 = silu_mul4(g4[tid + 1280], u4[tid + 1280]);

    float amax = fmaxf(fmaxf(f4_amax(v0), f4_amax(v1)), fmaxf(f4_amax(v2), f4_amax(v3)));
    amax = fmaxf(amax, fmaxf(f4_amax(v4), f4_amax(v5)));
    const float row_amax = fast_df2_block_max_f_256(amax, s_red.f, s_w.f, tid);
    const bool nz = (row_amax > 0.0f);
    const float qscale = nz ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = nz ? (127.0f / row_amax) : 0.0f;

    uint32_t lsum = 0u;
    dst[tid + 0] = fast_df2_pack4_u8(v0, qinv, nz, lsum);
    dst[tid + 256] = fast_df2_pack4_u8(v1, qinv, nz, lsum);
    dst[tid + 512] = fast_df2_pack4_u8(v2, qinv, nz, lsum);
    dst[tid + 768] = fast_df2_pack4_u8(v3, qinv, nz, lsum);
    dst[tid + 1024] = fast_df2_pack4_u8(v4, qinv, nz, lsum);
    dst[tid + 1280] = fast_df2_pack4_u8(v5, qinv, nz, lsum);
    const uint32_t row_sum = fast_df2_block_sum_u_256(lsum, s_red.u, s_w.u, tid);
    if (tid == 0) {
        x_scales[b] = qscale;
        x_sums[b] = row_sum;
    }
}

// Wave X50 (Bug #3 fix): Per-32-element blockwise U8_G32 IMMA quantization + 4-Cluster 0-shfl GEMM.
// Compressed lossless 4 B metadata (IEEE-754 fp16 scale + uint16_t raw u8 sum in [32, 8160]):
// halves metadata DRAM traffic (+25% -> +12.5%), cuts SMEM from 1,824 B -> 1,408 B (4-Cluster),
// and keeps 16-row meta loads aligned to a single 64 B coalesced cache line.
struct FastDf2G32Meta {
    uint16_t scale_f16;
    uint16_t sum_u16;
};
static_assert(sizeof(FastDf2G32Meta) == 4u, "FastDf2G32Meta must stay 4 B");

__device__ __host__ __forceinline__ uint16_t fast_df2_f32_to_f16_bits(float v) noexcept {
    if (!(v > 0.0f)) return 0u;
#if defined(__MUSA_ARCH__)
    _Float16 h = static_cast<_Float16>(v);
    uint16_t bits = 0u;
    __builtin_memcpy(&bits, &h, 2);
    if (bits == 0u) return 0x0001u;
    if (bits >= 0x7c00u) return 0x7bffu;
    return bits;
#else
    uint32_t u = 0u;
    std::memcpy(&u, &v, 4);
    const uint32_t exp = (u >> 23) & 0xffu;
    const uint32_t mant = u & 0x007fffffu;
    if (exp >= 143u) return 0x7bffu;
    if (exp <= 112u) {
        // fp16 min non-zero subnormal is 2^-24 (exp=103); below 2^-25 (exp<=101) clamp safely without UB shift.
        if (exp <= 101u) return 0x0001u;
        const uint32_t shift = 113u - exp; // guaranteed in [1..11], so shift+13 in [14..24]
        const uint32_t sig = mant | 0x00800000u;
        const uint32_t rem_mask = (1u << (shift + 13u)) - 1u;
        const uint32_t half = 1u << (shift + 12u);
        uint32_t out = sig >> (shift + 13u);
        const uint32_t rem = sig & rem_mask;
        if (rem > half || (rem == half && (out & 1u))) ++out;
        if (out == 0u) return 0x0001u;
        return static_cast<uint16_t>(out);
    }
    uint32_t hexp = exp - 112u;
    uint32_t hmant = mant >> 13;
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u))) {
        ++hmant;
        if (hmant == 0x400u) {
            hmant = 0u;
            ++hexp;
            if (hexp >= 31u) return 0x7bffu;
        }
    }
    return static_cast<uint16_t>((hexp << 10) | hmant);
#endif
}

__device__ __host__ __forceinline__ float fast_df2_f16_bits_to_f32(uint16_t h) noexcept {
#if defined(__MUSA_ARCH__)
    _Float16 f16;
    __builtin_memcpy(&f16, &h, 2);
    return static_cast<float>(f16);
#else
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t u = 0u;
    if (exp == 0u) {
        if (mant == 0u) return 0.0f;
        uint32_t m = mant;
        uint32_t e = 113u;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        u = (e << 23) | ((m & 0x03ffu) << 13);
    } else if (exp == 31u) {
        u = 0x7f800000u | (mant << 13);
    } else {
        u = ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
#endif
}

__device__ __host__ __forceinline__ uint32_t fast_df2_pack_g32_meta_u32(float scale, uint32_t sum32) noexcept {
    const uint32_t sf = static_cast<uint32_t>(fast_df2_f32_to_f16_bits(scale));
    const uint32_t su = sum32 & 0xffffu;
    return sf | (su << 16);
}

static constexpr uint32_t kFastDf2U8G32Tag = 0x473332u;

static inline size_t fast_df2_u8g32_meta_off(int n_in, int n_out) noexcept {
    if (!imma_u8_eligible_shape_pad(n_in, n_out)) return 0;
    const int n_out_pad = imma_pad64(n_out);
    return imma_align16(static_cast<size_t>(n_out_pad) * static_cast<size_t>(n_in));
}

static inline size_t fast_df2_u8g32_bytes(int n_in, int n_out) noexcept {
    const size_t moff = fast_df2_u8g32_meta_off(n_in, n_out);
    if (moff == 0) return 0;
    const int n_out_pad = imma_pad64(n_out);
    const size_t n_groups = static_cast<size_t>(n_in >> 5);
    return moff + imma_align16(static_cast<size_t>(n_out_pad) * n_groups * sizeof(FastDf2G32Meta));
}

static inline size_t fast_df2_u8g32_x_bytes(int n_in, int rows) noexcept {
    if (n_in <= 0 || (n_in & 31) != 0 || rows <= 0) return 0;
    const size_t codes_b = imma_align16(static_cast<size_t>(rows) * static_cast<size_t>(n_in));
    const size_t meta_b =
        imma_align16(static_cast<size_t>(rows) * static_cast<size_t>(n_in >> 5) * sizeof(FastDf2G32Meta));
    return codes_b + meta_b;
}

static void fast_df2_pack_u8g32_rows(const float* src_f32, uint8_t* dst_buf, int n_in, int n_out) {
    const size_t moff = fast_df2_u8g32_meta_off(n_in, n_out);
    if (moff == 0) return;
    const int n_out_pad = imma_pad64(n_out);
    const int k64 = n_in >> 6;
    std::memset(dst_buf, 0x80, moff);
    auto* codes_u32 = reinterpret_cast<uint32_t*>(dst_buf);
    auto* w_meta = reinterpret_cast<FastDf2G32Meta*>(dst_buf + moff);
    const size_t meta_cnt = static_cast<size_t>(n_out_pad) * static_cast<size_t>(k64 * 2);
    for (size_t i = 0; i < meta_cnt; ++i) {
        w_meta[i] = FastDf2G32Meta{0u, 4096u};
    }
    for (int r = 0; r < n_out; ++r) {
        const float* row_f = src_f32 + static_cast<size_t>(r) * static_cast<size_t>(n_in);
        const int b64 = r >> 6;
        const int sub = (r >> 4) & 3;
        const int r16 = r & 15;
        const int sub_base = r >> 4;
        for (int kt = 0; kt < k64; ++kt) {
            const float* src64 = row_f + static_cast<size_t>(kt) * 64u;
            float amax0 = 0.0f;
            float amax1 = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const float a0 = std::fabs(src64[j]);
                const float a1 = std::fabs(src64[j + 32]);
                if (a0 > amax0) amax0 = a0;
                if (a1 > amax1) amax1 = a1;
            }
            const float scale0 = (amax0 > 0.0f) ? (amax0 / 127.0f) : 0.0f;
            const float inv0 = (amax0 > 0.0f) ? (127.0f / amax0) : 0.0f;
            const float scale1 = (amax1 > 0.0f) ? (amax1 / 127.0f) : 0.0f;
            const float inv1 = (amax1 > 0.0f) ? (127.0f / amax1) : 0.0f;
            uint32_t wsum0 = 0u;
            uint32_t wsum1 = 0u;
            const size_t tile_u4_base =
                ((static_cast<size_t>(b64) * static_cast<size_t>(k64) + static_cast<size_t>(kt)) * 4u +
                 static_cast<size_t>(sub)) *
                64u;
            for (int k4 = 0; k4 < 4; ++k4) {
                const int lane = (r16 << 2) | k4;
                const size_t u32_base = (tile_u4_base + static_cast<size_t>(lane)) * 4u;
                for (int ks = 0; ks < 4; ++ks) {
                    const bool second = (ks >= 2);
                    const float inv = second ? inv1 : inv0;
                    uint32_t word = 0u;
                    for (int b = 0; b < 4; ++b) {
                        const float v = src64[ks * 16 + k4 * 4 + b];
                        int qi = (inv > 0.0f) ? static_cast<int>(std::lrintf(v * inv)) : 0;
                        qi = (qi < -127) ? -127 : ((qi > 127) ? 127 : qi);
                        const uint32_t u = static_cast<uint32_t>(qi + 128);
                        if (second) {
                            wsum1 += u;
                        } else {
                            wsum0 += u;
                        }
                        word |= (u << (b * 8));
                    }
                    codes_u32[u32_base + static_cast<size_t>(ks)] = word;
                }
            }
            const size_t mbase =
                ((static_cast<size_t>(sub_base) * static_cast<size_t>(k64) + static_cast<size_t>(kt)) * 2u) * 16u +
                static_cast<size_t>(r16);
            w_meta[mbase + 0u] = FastDf2G32Meta{fast_df2_f32_to_f16_bits(scale0), static_cast<uint16_t>(wsum0)};
            w_meta[mbase + 16u] = FastDf2G32Meta{fast_df2_f32_to_f16_bits(scale1), static_cast<uint16_t>(wsum1)};
        }
    }
}

__device__ __forceinline__ void fast_df2_quant_chunk2048_g32(float4 y0, float4 y1, bool valid0, bool valid1,
                                                             uint32_t* __restrict__ dst_u32_chunk,
                                                             uint32_t* __restrict__ dst_meta_u32_chunk,
                                                             int n_groups_valid, float* __restrict__ s_f,
                                                             uint32_t* __restrict__ s_u, int tid) {
    auto f4_amax = [](float4 v) -> float {
        return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    };
    float amax = valid0 ? f4_amax(y0) : 0.0f;
    if (valid1) amax = fmaxf(amax, f4_amax(y1));
    s_f[tid] = amax;
    __syncthreads();
    const int b4 = tid & ~3;
    const float g_amax = fmaxf(fmaxf(s_f[b4 + 0], s_f[b4 + 1]), fmaxf(s_f[b4 + 2], s_f[b4 + 3]));
    const bool nz = (g_amax > 0.0f);
    const float qscale = nz ? (g_amax * (1.0f / 127.0f)) : 0.0f;
#if defined(__MUSA_ARCH__)
    const float qinv = nz ? (127.0f * herd::musa_math::rcpf_fast(g_amax)) : 0.0f;
#else
    const float qinv = nz ? (127.0f / g_amax) : 0.0f;
#endif
    uint32_t lsum = 0u;
    const uint32_t p0 = valid0 ? fast_df2_pack4_u8(y0, qinv, nz, lsum) : (lsum += 512u, 0x80808080u);
    const uint32_t p1 = valid1 ? fast_df2_pack4_u8(y1, qinv, nz, lsum) : (lsum += 512u, 0x80808080u);
    if (valid0) dst_u32_chunk[2 * tid + 0] = p0;
    if (valid1) dst_u32_chunk[2 * tid + 1] = p1;
    s_u[tid] = lsum;
    __syncthreads();
    const int g32 = tid >> 2;
    if ((tid & 3) == 0 && g32 < n_groups_valid) {
        const uint32_t g_sum = s_u[tid + 0] + s_u[tid + 1] + s_u[tid + 2] + s_u[tid + 3];
        dst_meta_u32_chunk[g32] = fast_df2_pack_g32_meta_u32(qscale, g_sum);
    }
}

__global__ void __launch_bounds__(256, 4)
fast_df2_quant_rows_u8g32_kernel(const float* __restrict__ x, uint32_t* __restrict__ x_u32,
                                 FastDf2G32Meta* __restrict__ x_meta, int n_in, int rows) {
    const int chunk = int(blockIdx.x);
    const int r = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    if (r >= rows) return;
    __shared__ float s_f[256];
    __shared__ uint32_t s_u[256];
    const int n_f4 = n_in >> 2;
    const int base_f4 = chunk * 512;
    const int idx0 = base_f4 + 2 * tid;
    const int idx1 = idx0 + 1;
    const bool v0_ok = (idx0 < n_f4);
    const bool v1_ok = (idx1 < n_f4);
    const float4* xr4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * static_cast<size_t>(n_in));
    const float4 y0 = v0_ok ? xr4[idx0] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 y1 = v1_ok ? xr4[idx1] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int k32 = n_in >> 5;
    const int g_base = chunk * 64;
    const int g_valid = (k32 - g_base > 64) ? 64 : ((k32 > g_base) ? (k32 - g_base) : 0);
    FastDf2G32Meta* mc = x_meta + static_cast<size_t>(r) * static_cast<size_t>(k32) + static_cast<size_t>(g_base);
    fast_df2_quant_chunk2048_g32(
        y0, y1, v0_ok, v1_ok,
        x_u32 + static_cast<size_t>(r) * static_cast<size_t>(n_f4) + static_cast<size_t>(base_f4),
        reinterpret_cast<uint32_t*>(mc),
        g_valid, s_f, s_u, tid);
}

__global__ void __launch_bounds__(256, 4)
fast_df2_rms_norm_quant_u8g32_kernel(const float* __restrict__ h, const float* __restrict__ gamma,
                                     float* __restrict__ xn, uint32_t* __restrict__ x_u32,
                                     FastDf2G32Meta* __restrict__ x_meta, int n, float eps) {
    if (n != 2048) return;
    const int r = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    __shared__ float s_f[256];
    __shared__ uint32_t s_u[256];
    __shared__ float s_w[8];
    const int idx0 = 2 * tid;
    const int idx1 = idx0 + 1;
    const float4* h4 = reinterpret_cast<const float4*>(h + static_cast<size_t>(r) * 2048u);
    const float4* g4 = reinterpret_cast<const float4*>(gamma);
    float4* xn4 = reinterpret_cast<float4*>(xn + static_cast<size_t>(r) * 2048u);
    const float4 x0 = h4[idx0];
    const float4 x1 = h4[idx1];
    float ss = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x0.z, x0.z, x0.w * x0.w)));
    ss = fmaf(x1.x, x1.x, fmaf(x1.y, x1.y, fmaf(x1.z, x1.z, fmaf(x1.w, x1.w, ss))));
    const float tot_ss = fast_df2_block_sum_f_256(ss, s_f, s_w, tid);
    const float rms_scale = fast_df2_rsqrtf(tot_ss * (1.0f / 2048.0f) + eps);
    const float4 gm0 = g4[idx0];
    const float4 gm1 = g4[idx1];
    const float4 y0 = make_float4(x0.x * rms_scale * gm0.x, x0.y * rms_scale * gm0.y,
                                  x0.z * rms_scale * gm0.z, x0.w * rms_scale * gm0.w);
    const float4 y1 = make_float4(x1.x * rms_scale * gm1.x, x1.y * rms_scale * gm1.y,
                                  x1.z * rms_scale * gm1.z, x1.w * rms_scale * gm1.w);
    xn4[idx0] = y0;
    xn4[idx1] = y1;
    FastDf2G32Meta* mc = x_meta + static_cast<size_t>(r) * 64u;
    fast_df2_quant_chunk2048_g32(y0, y1, true, true, x_u32 + static_cast<size_t>(r) * 512u,
                                 reinterpret_cast<uint32_t*>(mc),
                                 64, s_f, s_u, tid);
}

__global__ void __launch_bounds__(256, 4)
fast_df2_conv_prepare_quant_u8g32_kernel(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride,
                                         const float* __restrict__ base, uint32_t* __restrict__ x_u32,
                                         FastDf2G32Meta* __restrict__ x_meta, int h_dim, int group) {
    if (h_dim != 2048 || group != 16) return;
    const int b = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    __shared__ float s_f[256];
    __shared__ uint32_t s_u[256];
    const int idx0 = 2 * tid;
    const int idx1 = idx0 + 1;
    const int g = tid >> 1;
    const float* dyn_row = dyn + static_cast<size_t>(b) * static_cast<size_t>(dyn_stride);
    const float4* base4 = reinterpret_cast<const float4*>(base);
    const float4* x4_b = reinterpret_cast<const float4*>(x + static_cast<size_t>(b) * 2048u);
    const float d0 = dyn_row[g];
    const float4 b0_0 = base4[idx0];
    const float4 b0_1 = base4[idx1];
    const float4 x0_0 = x4_b[idx0];
    const float4 x0_1 = x4_b[idx1];
    float4 v0 = make_float4(fmaf(b0_0.x + d0, x0_0.x, 0.0f), fmaf(b0_0.y + d0, x0_0.y, 0.0f),
                            fmaf(b0_0.z + d0, x0_0.z, 0.0f), fmaf(b0_0.w + d0, x0_0.w, 0.0f));
    float4 v1 = make_float4(fmaf(b0_1.x + d0, x0_1.x, 0.0f), fmaf(b0_1.y + d0, x0_1.y, 0.0f),
                            fmaf(b0_1.z + d0, x0_1.z, 0.0f), fmaf(b0_1.w + d0, x0_1.w, 0.0f));
    if (b > 0) {
        const float d1 = dyn_row[128 + g];
        const float4 b1_0 = base4[512 + idx0];
        const float4 b1_1 = base4[512 + idx1];
        const float4* x4_bm1 = reinterpret_cast<const float4*>(x + static_cast<size_t>(b - 1) * 2048u);
        const float4 x1_0 = x4_bm1[idx0];
        const float4 x1_1 = x4_bm1[idx1];
        v0 = make_float4(fmaf(b1_0.x + d1, x1_0.x, v0.x), fmaf(b1_0.y + d1, x1_0.y, v0.y),
                         fmaf(b1_0.z + d1, x1_0.z, v0.z), fmaf(b1_0.w + d1, x1_0.w, v0.w));
        v1 = make_float4(fmaf(b1_1.x + d1, x1_1.x, v1.x), fmaf(b1_1.y + d1, x1_1.y, v1.y),
                         fmaf(b1_1.z + d1, x1_1.z, v1.z), fmaf(b1_1.w + d1, x1_1.w, v1.w));
    }
    FastDf2G32Meta* mc = x_meta + static_cast<size_t>(b) * 64u;
    fast_df2_quant_chunk2048_g32(v0, v1, true, true, x_u32 + static_cast<size_t>(b) * 512u,
                                 reinterpret_cast<uint32_t*>(mc),
                                 64, s_f, s_u, tid);
}

__global__ void __launch_bounds__(256, 4)
fast_df2_conv_res_rms_quant_u8g32_kernel(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride,
                                         const float* __restrict__ base, float* __restrict__ h,
                                         const float* __restrict__ gamma, float* __restrict__ out,
                                         uint32_t* __restrict__ x_u32, FastDf2G32Meta* __restrict__ x_meta,
                                         int h_dim, int group, float eps) {
    if (h_dim != 2048 || group != 16) return;
    const int b = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    __shared__ float s_f[256];
    __shared__ uint32_t s_u[256];
    __shared__ float s_w[8];
    const int idx0 = 2 * tid;
    const int idx1 = idx0 + 1;
    const int g = tid >> 1;
    const int dyn_half = dyn_stride >> 1;
    const float* dyn_row =
        dyn + static_cast<size_t>(b) * static_cast<size_t>(dyn_stride) + static_cast<size_t>(dyn_half);
    const float4* base4 = reinterpret_cast<const float4*>(base);
    const float4* x4_b = reinterpret_cast<const float4*>(x + static_cast<size_t>(b) * 2048u);
    float4* h4_b = reinterpret_cast<float4*>(h + static_cast<size_t>(b) * 2048u);
    const float4* g4 = reinterpret_cast<const float4*>(gamma);
    float4* out4_b = reinterpret_cast<float4*>(out + static_cast<size_t>(b) * 2048u);
    const float d0 = dyn_row[g];
    const float4 b0_0 = base4[idx0];
    const float4 b0_1 = base4[idx1];
    const float4 x0_0 = x4_b[idx0];
    const float4 x0_1 = x4_b[idx1];
    float4 acc0 = make_float4(fmaf(b0_0.x + d0, x0_0.x, 0.0f), fmaf(b0_0.y + d0, x0_0.y, 0.0f),
                              fmaf(b0_0.z + d0, x0_0.z, 0.0f), fmaf(b0_0.w + d0, x0_0.w, 0.0f));
    float4 acc1 = make_float4(fmaf(b0_1.x + d0, x0_1.x, 0.0f), fmaf(b0_1.y + d0, x0_1.y, 0.0f),
                              fmaf(b0_1.z + d0, x0_1.z, 0.0f), fmaf(b0_1.w + d0, x0_1.w, 0.0f));
    if (b > 0) {
        const float d1 = dyn_row[128 + g];
        const float4 b1_0 = base4[512 + idx0];
        const float4 b1_1 = base4[512 + idx1];
        const float4* x4_bm1 = reinterpret_cast<const float4*>(x + static_cast<size_t>(b - 1) * 2048u);
        const float4 x1_0 = x4_bm1[idx0];
        const float4 x1_1 = x4_bm1[idx1];
        acc0 = make_float4(fmaf(b1_0.x + d1, x1_0.x, acc0.x), fmaf(b1_0.y + d1, x1_0.y, acc0.y),
                           fmaf(b1_0.z + d1, x1_0.z, acc0.z), fmaf(b1_0.w + d1, x1_0.w, acc0.w));
        acc1 = make_float4(fmaf(b1_1.x + d1, x1_1.x, acc1.x), fmaf(b1_1.y + d1, x1_1.y, acc1.y),
                           fmaf(b1_1.z + d1, x1_1.z, acc1.z), fmaf(b1_1.w + d1, x1_1.w, acc1.w));
    }
    const float4 hp0 = h4_b[idx0];
    const float4 hp1 = h4_b[idx1];
    const float4 hv0 = make_float4(hp0.x + acc0.x, hp0.y + acc0.y, hp0.z + acc0.z, hp0.w + acc0.w);
    const float4 hv1 = make_float4(hp1.x + acc1.x, hp1.y + acc1.y, hp1.z + acc1.z, hp1.w + acc1.w);
    h4_b[idx0] = hv0;
    h4_b[idx1] = hv1;
    float ss = fmaf(hv0.x, hv0.x, fmaf(hv0.y, hv0.y, fmaf(hv0.z, hv0.z, hv0.w * hv0.w)));
    ss = fmaf(hv1.x, hv1.x, fmaf(hv1.y, hv1.y, fmaf(hv1.z, hv1.z, fmaf(hv1.w, hv1.w, ss))));
    const float tot_ss = fast_df2_block_sum_f_256(ss, s_f, s_w, tid);
    const float rms_scale = fast_df2_rsqrtf(tot_ss * (1.0f / 2048.0f) + eps);
    const float4 gm0 = g4[idx0];
    const float4 gm1 = g4[idx1];
    const float4 y0 = make_float4(hv0.x * rms_scale * gm0.x, hv0.y * rms_scale * gm0.y,
                                  hv0.z * rms_scale * gm0.z, hv0.w * rms_scale * gm0.w);
    const float4 y1 = make_float4(hv1.x * rms_scale * gm1.x, hv1.y * rms_scale * gm1.y,
                                  hv1.z * rms_scale * gm1.z, hv1.w * rms_scale * gm1.w);
    out4_b[idx0] = y0;
    out4_b[idx1] = y1;
    FastDf2G32Meta* mc = x_meta + static_cast<size_t>(b) * 64u;
    fast_df2_quant_chunk2048_g32(y0, y1, true, true, x_u32 + static_cast<size_t>(b) * 512u,
                                 reinterpret_cast<uint32_t*>(mc),
                                 64, s_f, s_u, tid);
}

__global__ void __launch_bounds__(256, 4)
fast_df2_swiglu_quant_u8g32_kernel(const float* __restrict__ gu, uint32_t* __restrict__ x_u32,
                                   FastDf2G32Meta* __restrict__ x_meta, int inter, int rows) {
    if (inter != 6144) return;
    const int b = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    if (b >= rows) return;
    __shared__ float s_f[256];
    __shared__ uint32_t s_u[256];
    const float4* g4 = reinterpret_cast<const float4*>(gu + static_cast<size_t>(b) * 12288u);
    const float4* u4 = g4 + 1536u;
    auto silu_mul4 = [](float4 g, float4 u) -> float4 {
        return make_float4((g.x * fast_df2_sigmoidf(g.x)) * u.x, (g.y * fast_df2_sigmoidf(g.y)) * u.y,
                           (g.z * fast_df2_sigmoidf(g.z)) * u.z, (g.w * fast_df2_sigmoidf(g.w)) * u.w);
    };
    for (int c = 0; c < 3; ++c) {
        if (c > 0) __syncthreads();
        const int idx0 = c * 512 + 2 * tid;
        const int idx1 = idx0 + 1;
        const float4 y0 = silu_mul4(g4[idx0], u4[idx0]);
        const float4 y1 = silu_mul4(g4[idx1], u4[idx1]);
        FastDf2G32Meta* mc = x_meta + static_cast<size_t>(b) * 192u + static_cast<size_t>(c) * 64u;
        fast_df2_quant_chunk2048_g32(y0, y1, true, true,
                                     x_u32 + static_cast<size_t>(b) * 1536u + static_cast<size_t>(c) * 512u,
                                     reinterpret_cast<uint32_t*>(mc),
                                     64, s_f, s_u, tid);
    }
}

template <bool FIXED_FULL>
__global__ void __launch_bounds__(128, 4)
fast_df2_u8g32_c64_souter_smemb_n8_1_kernel(const uint4* __restrict__ w64,
                                            const FastDf2G32Meta* __restrict__ w_meta,
                                            const uint32_t* __restrict__ x_u32,
                                            const FastDf2G32Meta* __restrict__ x_meta,
                                            float* __restrict__ y, float out_scale,
                                            int logical_n_out, int k, int rows) {
    const int lane = int(threadIdx.x);
    const int k64 = k >> 6;
    const int k32 = k >> 5;
    const int k_u4 = k >> 4;
    const int sub_base = int(blockIdx.x);
    const int b64 = sub_base >> 2;
    const int sub0 = sub_base & 3;
    const uint4* wp =
        w64 + (static_cast<size_t>(b64) * static_cast<size_t>(k64) * 4u + static_cast<size_t>(sub0)) * 64u +
        static_cast<size_t>(lane & 63);
    const uint32_t* w_meta_u32 = reinterpret_cast<const uint32_t*>(w_meta);
    const uint32_t* x_meta_u32 = reinterpret_cast<const uint32_t*>(x_meta);

    const bool act_a = (lane < 64);
    const bool act_b = (lane < 32);
    const int b_c8 = lane >> 2;
    const int b_k4 = lane & 3;
    const int rb = b_c8 << 3;
    const int r16 = lane >> 3;
    const int c8 = lane & 7;
    const bool act_col = FIXED_FULL || (c8 < rows);

    __shared__ uint4 s_x[64];
    __shared__ uint32_t s_wm[4][16];
    __shared__ uint32_t s_xm[4][8];
    static_assert(sizeof(s_x) + sizeof(s_wm) + sizeof(s_xm) == 1408u, "u8g32 4B SMEM must stay 1,408 B (4-Cluster)");
    const uint32_t* const sx_u32 = reinterpret_cast<const uint32_t*>(s_x);

    uint4 wc = {0u, 0u, 0u, 0u};
    if (k64 > 0 && act_a) wc = wp[0];

    float facc = 0.0f;

#pragma unroll 1
    for (int kt0 = 0; kt0 < k64; kt0 += 2) {
        if (kt0 > 0) __syncthreads();
        if (lane < 64) {
            const int bx_r = lane >> 3;
            const int bx_q = lane & 7;
            const bool act_row = FIXED_FULL || (bx_r < rows);
            uint4 xv = {0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};
            const int q_abs = (kt0 << 2) + bx_q;
            if (act_row && q_abs < k_u4) {
                const uint4* xp_row =
                    reinterpret_cast<const uint4*>(x_u32) + static_cast<size_t>(bx_r) * static_cast<size_t>(k_u4);
                xv = xp_row[static_cast<size_t>(q_abs)];
            }
            s_x[(bx_r << 3) | (bx_q ^ bx_r)] = xv;
        } else {
            const int t64 = lane - 64;
            const int gh = t64 >> 4;
            const int rr = t64 & 15;
            uint32_t mv = (4096u << 16);
            if ((kt0 + (gh >> 1)) < k64) {
                const size_t midx =
                    ((static_cast<size_t>(sub_base) * static_cast<size_t>(k64) + static_cast<size_t>(kt0)) * 2u +
                     static_cast<size_t>(gh)) *
                        16u +
                    static_cast<size_t>(rr);
                mv = w_meta_u32[midx];
            }
            s_wm[gh][rr] = mv;
        }
        if (lane < 32) {
            const int xc_g = lane >> 3;
            const int xc_r = lane & 7;
            const int g_abs = (kt0 << 1) + xc_g;
            uint32_t xm = (4096u << 16);
            if ((FIXED_FULL || xc_r < rows) && g_abs < k32) {
                xm = x_meta_u32[static_cast<size_t>(xc_r) * static_cast<size_t>(k32) + static_cast<size_t>(g_abs)];
            }
            s_xm[xc_g][xc_r] = xm;
        }
        __syncthreads();

        const int kt_rem = k64 - kt0;
        const int kt_cnt = (kt_rem < 2) ? kt_rem : 2;
#pragma unroll 1
        for (int ks = 0; ks < kt_cnt; ++ks) {
            const int kt = kt0 + ks;
            uint4 wn = {0u, 0u, 0u, 0u};
            if (kt + 1 < k64 && act_a) wn = wp[static_cast<size_t>(kt + 1) * 256u];

            int ax = int(wc.x), ay = int(wc.y), az = int(wc.z), aw = int(wc.w);
            int bx = int(0x80808080u), by = int(0x80808080u), bz = int(0x80808080u), bw = int(0x80808080u);
            if (act_b) {
                const int q0 = ks << 2;
                bx = int(sx_u32[((rb | ((q0 | 0) ^ b_c8)) << 2) | b_k4]);
                by = int(sx_u32[((rb | ((q0 | 1) ^ b_c8)) << 2) | b_k4]);
                bz = int(sx_u32[((rb | ((q0 | 2) ^ b_c8)) << 2) | b_k4]);
                bw = int(sx_u32[((rb | ((q0 | 3) ^ b_c8)) << 2) | b_k4]);
            }
            int32_t acc0 = 0;
            int32_t acc1 = 0;
#if defined(__MUSA_ARCH__)
            __musa_imma_m16n8k16_mma(&acc0, &ax, &bx, &acc0, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc0, &ay, &by, &acc0, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc1, &az, &bz, &acc1, 0, 0, 0, false, 0, 1);
            __musa_imma_m16n8k16_mma(&acc1, &aw, &bw, &acc1, 0, 0, 0, false, 0, 1);
#else
            (void)ax; (void)ay; (void)az; (void)aw;
            (void)bx; (void)by; (void)bz; (void)bw;
#endif
            wc = wn;
            if (act_col) {
                const uint32_t wm0 = s_wm[ks * 2 + 0][r16];
                const uint32_t xm0 = s_xm[ks * 2 + 0][c8];
                const int32_t d0 = acc0 - static_cast<int32_t>(((wm0 >> 16) + (xm0 >> 16)) << 7) + 524288;
                facc = fmaf(static_cast<float>(d0),
                            fast_df2_f16_bits_to_f32(static_cast<uint16_t>(wm0)) *
                                fast_df2_f16_bits_to_f32(static_cast<uint16_t>(xm0)),
                            facc);
                const uint32_t wm1 = s_wm[ks * 2 + 1][r16];
                const uint32_t xm1 = s_xm[ks * 2 + 1][c8];
                const int32_t d1 = acc1 - static_cast<int32_t>(((wm1 >> 16) + (xm1 >> 16)) << 7) + 524288;
                facc = fmaf(static_cast<float>(d1),
                            fast_df2_f16_bits_to_f32(static_cast<uint16_t>(wm1)) *
                                fast_df2_f16_bits_to_f32(static_cast<uint16_t>(xm1)),
                            facc);
            }
        }
    }

    const int mr = sub_base * 16 + r16;
    if (mr < logical_n_out && act_col) {
        y[static_cast<size_t>(c8) * static_cast<size_t>(logical_n_out) + static_cast<size_t>(mr)] = facc * out_scale;
    }
}

static bool fast_df2_quant_u8g32(const float* x, int n_in, int rows, void* scratch, size_t scratch_bytes,
                                 cudaStream_t st, uint32_t*& x_u32_out, FastDf2G32Meta*& x_meta_out) {
    const size_t need = fast_df2_u8g32_x_bytes(n_in, rows);
    if (!x || !scratch || need == 0 || need > scratch_bytes || rows < 1 || rows > 8) return false;
    const size_t codes_b = imma_align16(static_cast<size_t>(rows) * static_cast<size_t>(n_in));
    auto* base = static_cast<uint8_t*>(scratch);
    x_u32_out = reinterpret_cast<uint32_t*>(base);
    x_meta_out = reinterpret_cast<FastDf2G32Meta*>(base + codes_b);
    const unsigned chunks = static_cast<unsigned>((n_in + 2047) / 2048);
    fast_df2_quant_rows_u8g32_kernel<<<dim3(chunks, static_cast<unsigned>(rows)), 256, 0, st>>>(
        x, x_u32_out, x_meta_out, n_in, rows);
    return true;
}

static bool fast_df2_u8g32_decode_prequant(const ImmaU8Meta& w, const uint32_t* x_u32,
                                           const FastDf2G32Meta* x_meta, int x_n_in, int rows,
                                           float* y, cudaStream_t st, float out_scale) {
    if (!w.base || w.orig_type != kFastDf2U8G32Tag || !x_u32 || !x_meta || !y) return false;
    if (x_n_in != w.n_in || rows < 1 || rows > 8 || (w.n_in & 63) != 0) return false;
    const int n_out_pad = (w.n_out_padded > 0) ? w.n_out_padded : imma_pad64(w.n_out);
    const unsigned blocks = static_cast<unsigned>(n_out_pad >> 4);
    const auto* w64 = static_cast<const uint4*>(w.base);
    const auto* wm = reinterpret_cast<const FastDf2G32Meta*>(static_cast<const uint8_t*>(w.base) + w.scales_off);
    if (rows == 8) {
        fast_df2_u8g32_c64_souter_smemb_n8_1_kernel<true><<<blocks, 128, 0, st>>>(
            w64, wm, x_u32, x_meta, y, out_scale, w.n_out, w.n_in, 8);
    } else {
        fast_df2_u8g32_c64_souter_smemb_n8_1_kernel<false><<<blocks, 128, 0, st>>>(
            w64, wm, x_u32, x_meta, y, out_scale, w.n_out, w.n_in, rows);
    }
    return true;
}

__global__ void __launch_bounds__(256, 4)
fast_df2_fill_embed_kernel(const float* __restrict__ anchor_emb, const float* __restrict__ mask_emb,
                           float* __restrict__ out, int n, int rows) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= n) return;
    out[i] = anchor_emb[i];
    const float mv = mask_emb[i];
    for (int r = 1; r < rows; ++r) out[(size_t)r * (size_t)n + (size_t)i] = mv;
}

struct FastDf2DraftArgs {
    int64_t anchor_pos;
    int32_t epoch;
    int32_t anchor_tok;
};

__device__ __forceinline__ void fast_df2_rope_table_body(int64_t pos_base, int rows,
                                                         const double* __restrict__ inv_tab,
                                                         float* __restrict__ table) {
    const int r = int(blockIdx.x);
    const int i = int(threadIdx.x);
    if (r >= rows || i >= 64) return;
    const double inv = inv_tab[i];
    const double two_pi = 6.283185307179586476925286766559;
    double ang = (double)(pos_base + (int64_t)r) * inv;
    ang -= two_pi * rint(ang / two_pi);
    float s = 0.0f;
    float c = 1.0f;
    sincosf((float)ang, &s, &c);
    table[(r * 2 + 0) * 64 + i] = c;
    table[(r * 2 + 1) * 64 + i] = s;
}

__global__ void fast_df2_rope_table_kernel(int64_t pos_base, int rows, const double* __restrict__ inv_tab,
                                           float* __restrict__ table) {
    fast_df2_rope_table_body(pos_base, rows, inv_tab, table);
}

__global__ void fast_df2_rope_table_d_kernel(const FastDf2DraftArgs* __restrict__ d_args, int rows,
                                             const double* __restrict__ inv_tab, float* __restrict__ table) {
    fast_df2_rope_table_body(d_args->anchor_pos, rows, inv_tab, table);
}

__global__ void __launch_bounds__(128, 4)
fast_df2_norm_rope_qkv_split_kernel(const float* __restrict__ qkv,
                                    const float* __restrict__ gq, const float* __restrict__ gk,
                                    const float* __restrict__ table,
                                    float* __restrict__ qo, float* __restrict__ ko, float* __restrict__ vo,
                                    int q_heads, int k_heads, float eps) {
    const int r = int(blockIdx.x);
    const int hh = int(blockIdx.y);
    const int d = int(threadIdx.x);
    const size_t row_stride = static_cast<size_t>(q_heads + 2 * k_heads) * 128u;
    const float* row_in = qkv + static_cast<size_t>(r) * row_stride;
    if (hh >= q_heads + k_heads) {
        const int vh = hh - (q_heads + k_heads);
        vo[(static_cast<size_t>(r) * static_cast<size_t>(k_heads) + static_cast<size_t>(vh)) * 128u +
           static_cast<size_t>(d)] =
            row_in[static_cast<size_t>(q_heads + k_heads + vh) * 128u + static_cast<size_t>(d)];
        return;
    }
    const bool isq = (hh < q_heads);
    const int h = isq ? hh : (hh - q_heads);
    const int heads = isq ? q_heads : k_heads;
    const float* gamma = isq ? gq : gk;
    float* out = isq ? qo : ko;
    __shared__ float s_red[128];
    __shared__ float s_y[128];
    const float x = row_in[static_cast<size_t>(hh) * 128u + static_cast<size_t>(d)];
    s_red[d] = x * x;
    __syncthreads();
    if (d < 16) {
        s_red[d] = ((s_red[d] + s_red[d + 16]) + (s_red[d + 32] + s_red[d + 48])) +
                   ((s_red[d + 64] + s_red[d + 80]) + (s_red[d + 96] + s_red[d + 112]));
    }
    __syncthreads();
    const float tot = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) +
                      ((s_red[4] + s_red[5]) + (s_red[6] + s_red[7])) +
                      ((s_red[8] + s_red[9]) + (s_red[10] + s_red[11])) +
                      ((s_red[12] + s_red[13]) + (s_red[14] + s_red[15]));
    const float v = x * fast_df2_rsqrtf(tot * (1.0f / 128.0f) + eps) * gamma[d];
    s_y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i];
    const float sn = table[(r * 2 + 1) * 64 + i];
    out[(static_cast<size_t>(r) * static_cast<size_t>(heads) + static_cast<size_t>(h)) * 128u +
        static_cast<size_t>(d)] = (d < 64) ? (v * c - s_y[d + 64] * sn) : (v * c + s_y[d - 64] * sn);
}

__global__ void __launch_bounds__(128, 4)
fast_df2_kv_ring_write_fused_kernel(const float* __restrict__ kv_fused,
                                    const float* __restrict__ gk, const float* __restrict__ table,
                                    float* __restrict__ kring, float* __restrict__ vring,
                                    int64_t* __restrict__ tag, int64_t pos_base, int32_t epoch,
                                    int ring_slots, int k_heads, float eps) {
    const int r = int(blockIdx.x);
    const int h = int(blockIdx.y);
    const int d = int(threadIdx.x);
    __shared__ float s_red[128];
    __shared__ float s_y[128];
    const size_t kv_stride = static_cast<size_t>(2 * k_heads) * 128u;
    const float* row = kv_fused + static_cast<size_t>(r) * kv_stride;
    const float x = row[static_cast<size_t>(h) * 128u + static_cast<size_t>(d)];
    s_red[d] = x * x;
    __syncthreads();
    if (d < 16) {
        s_red[d] = ((s_red[d] + s_red[d + 16]) + (s_red[d + 32] + s_red[d + 48])) +
                   ((s_red[d + 64] + s_red[d + 80]) + (s_red[d + 96] + s_red[d + 112]));
    }
    __syncthreads();
    const float tot = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) +
                      ((s_red[4] + s_red[5]) + (s_red[6] + s_red[7])) +
                      ((s_red[8] + s_red[9]) + (s_red[10] + s_red[11])) +
                      ((s_red[12] + s_red[13]) + (s_red[14] + s_red[15]));
    const float v = x * fast_df2_rsqrtf(tot * (1.0f / 128.0f) + eps) * gk[d];
    s_y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i];
    const float sn = table[(r * 2 + 1) * 64 + i];
    const float roped = (d < 64) ? (v * c - s_y[d + 64] * sn) : (v * c + s_y[d - 64] * sn);
    const int64_t p = pos_base + (int64_t)r;
    const int slot = int(p % (int64_t)ring_slots);
    const size_t at = ((size_t)h * (size_t)ring_slots + (size_t)slot) * 128u + (size_t)d;
    kring[at] = roped;
    vring[at] = row[static_cast<size_t>(k_heads + h) * 128u + static_cast<size_t>(d)];
    if (tag != nullptr && h == 0 && d == 0) {
        const int64_t ep = static_cast<int64_t>(static_cast<uint32_t>(epoch)) << 32;
        tag[slot] = ep | p;
    }
}

// Wave X16-A: 4-Q-head shared-KV float4 4-key-tile online-softmax GQA kernel:
//   - grid = dim3(B, n_kv, (n_heads / n_kv) / 4), block = 128T (4 Q heads x 32 float4 lanes).
//   - 4x lower KV bandwidth (4 Q heads share identical K/V loads) + 128-bit float4 loads.
//   - Zero 64-bit modulo in key loop (incremental slot wrap) + 2-stage 32->8->1 reduction
//     (3 barriers per 4 keys vs 36 barriers/4 keys in v1 -> 12x fewer barriers).
//   - Static SMEM = 2,048 B (s_red[4][4][32]), strictly 0-shfl, <=44 VGPR, 0 B LMEM spill.
__device__ __forceinline__ void
fast_df2_gqa_attn_0spill_body(const float* __restrict__ q,
                                const float* __restrict__ kring, const float* __restrict__ vring,
                                const float* __restrict__ kblk, const float* __restrict__ vblk,
                                const int64_t* __restrict__ tag,
                                float* __restrict__ ao,
                                int64_t anchor_pos, int32_t epoch,
                                int ring_slots, int window, int n_heads, int n_kv,
                                int n_blk, int is_causal) {
    const int b = int(blockIdx.x);
    const int kvh = int(blockIdx.y);
    const int qgrp = int(blockIdx.z);
    const int tid = int(threadIdx.x);
    const int sub = tid >> 5;
    const int lane = tid & 31;
    const int gqa = n_heads / n_kv;
    const int qh = kvh * gqa + qgrp * 4 + sub;
    const float scale = fast_df2_rsqrtf(128.0f);

    const float4* q4 = reinterpret_cast<const float4*>(
        q + ((size_t)b * (size_t)n_heads + (size_t)qh) * 128u);
    const float4 qr = q4[lane];
    const float4 qv = make_float4(qr.x * scale, qr.y * scale, qr.z * scale, qr.w * scale);

    const int64_t s = anchor_pos;
    const int64_t q_pos = s + (int64_t)b;
    const int64_t win_lo =
        (window > 0 && (q_pos - (int64_t)(window - 1)) > 0) ? (q_pos - (int64_t)(window - 1)) : 0;
    const int64_t ctx_hi = s;
    const int64_t ep = static_cast<int64_t>(static_cast<uint32_t>(epoch)) << 32;

    const float4* kring_h = reinterpret_cast<const float4*>(
        kring + (size_t)kvh * (size_t)ring_slots * 128u);
    const float4* vring_h = reinterpret_cast<const float4*>(
        vring + (size_t)kvh * (size_t)ring_slots * 128u);
    const float4* kblk4 = reinterpret_cast<const float4*>(kblk);
    const float4* vblk4 = reinterpret_cast<const float4*>(vblk);

    __shared__ float s_red[4][4][32];
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float4 acc_o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    auto step_tile4 = [&](unsigned vmask, const float4* k_base, const float4* v_base,
                          size_t o0, size_t o1, size_t o2, size_t o3) {
        float dp0 = 0.0f, dp1 = 0.0f, dp2 = 0.0f, dp3 = 0.0f;
        if (vmask & 1u) {
            const float4 kv = k_base[o0 + (size_t)lane];
            dp0 = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
        }
        if (vmask & 2u) {
            const float4 kv = k_base[o1 + (size_t)lane];
            dp1 = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
        }
        if (vmask & 4u) {
            const float4 kv = k_base[o2 + (size_t)lane];
            dp2 = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
        }
        if (vmask & 8u) {
            const float4 kv = k_base[o3 + (size_t)lane];
            dp3 = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
        }
        s_red[sub][0][lane] = dp0;
        s_red[sub][1][lane] = dp1;
        s_red[sub][2][lane] = dp2;
        s_red[sub][3][lane] = dp3;
        __syncthreads();
        if (lane < 8) {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                s_red[sub][kk][lane] = (s_red[sub][kk][lane] + s_red[sub][kk][lane + 8]) +
                                       (s_red[sub][kk][lane + 16] + s_red[sub][kk][lane + 24]);
            }
        }
        __syncthreads();
        float sc0 = -INFINITY, sc1 = -INFINITY, sc2 = -INFINITY, sc3 = -INFINITY;
        if (vmask & 1u) {
            sc0 = ((s_red[sub][0][0] + s_red[sub][0][1]) + (s_red[sub][0][2] + s_red[sub][0][3])) +
                  ((s_red[sub][0][4] + s_red[sub][0][5]) + (s_red[sub][0][6] + s_red[sub][0][7]));
        }
        if (vmask & 2u) {
            sc1 = ((s_red[sub][1][0] + s_red[sub][1][1]) + (s_red[sub][1][2] + s_red[sub][1][3])) +
                  ((s_red[sub][1][4] + s_red[sub][1][5]) + (s_red[sub][1][6] + s_red[sub][1][7]));
        }
        if (vmask & 4u) {
            sc2 = ((s_red[sub][2][0] + s_red[sub][2][1]) + (s_red[sub][2][2] + s_red[sub][2][3])) +
                  ((s_red[sub][2][4] + s_red[sub][2][5]) + (s_red[sub][2][6] + s_red[sub][2][7]));
        }
        if (vmask & 8u) {
            sc3 = ((s_red[sub][3][0] + s_red[sub][3][1]) + (s_red[sub][3][2] + s_red[sub][3][3])) +
                  ((s_red[sub][3][4] + s_red[sub][3][5]) + (s_red[sub][3][6] + s_red[sub][3][7]));
        }
        __syncthreads();

        float tmax = m_max;
        if (vmask & 1u) tmax = fmaxf(tmax, sc0);
        if (vmask & 2u) tmax = fmaxf(tmax, sc1);
        if (vmask & 4u) tmax = fmaxf(tmax, sc2);
        if (vmask & 8u) tmax = fmaxf(tmax, sc3);
        const float alpha = (m_max == -INFINITY) ? 0.0f : fast_df2_expf(m_max - tmax);
        l_sum *= alpha;
        acc_o.x *= alpha;
        acc_o.y *= alpha;
        acc_o.z *= alpha;
        acc_o.w *= alpha;
        if (vmask & 1u) {
            const float pw = fast_df2_expf(sc0 - tmax);
            l_sum += pw;
            const float4 vv = v_base[o0 + (size_t)lane];
            acc_o.x = fmaf(pw, vv.x, acc_o.x);
            acc_o.y = fmaf(pw, vv.y, acc_o.y);
            acc_o.z = fmaf(pw, vv.z, acc_o.z);
            acc_o.w = fmaf(pw, vv.w, acc_o.w);
        }
        if (vmask & 2u) {
            const float pw = fast_df2_expf(sc1 - tmax);
            l_sum += pw;
            const float4 vv = v_base[o1 + (size_t)lane];
            acc_o.x = fmaf(pw, vv.x, acc_o.x);
            acc_o.y = fmaf(pw, vv.y, acc_o.y);
            acc_o.z = fmaf(pw, vv.z, acc_o.z);
            acc_o.w = fmaf(pw, vv.w, acc_o.w);
        }
        if (vmask & 4u) {
            const float pw = fast_df2_expf(sc2 - tmax);
            l_sum += pw;
            const float4 vv = v_base[o2 + (size_t)lane];
            acc_o.x = fmaf(pw, vv.x, acc_o.x);
            acc_o.y = fmaf(pw, vv.y, acc_o.y);
            acc_o.z = fmaf(pw, vv.z, acc_o.z);
            acc_o.w = fmaf(pw, vv.w, acc_o.w);
        }
        if (vmask & 8u) {
            const float pw = fast_df2_expf(sc3 - tmax);
            l_sum += pw;
            const float4 vv = v_base[o3 + (size_t)lane];
            acc_o.x = fmaf(pw, vv.x, acc_o.x);
            acc_o.y = fmaf(pw, vv.y, acc_o.y);
            acc_o.z = fmaf(pw, vv.z, acc_o.z);
            acc_o.w = fmaf(pw, vv.w, acc_o.w);
        }
        m_max = tmax;
    };

    int slot = 0;
    if (win_lo < ctx_hi) {
        const int64_t q_quo = win_lo / (int64_t)ring_slots;
        slot = int(win_lo - q_quo * (int64_t)ring_slots);
    }
    for (int64_t p0 = win_lo; p0 < ctx_hi; p0 += 4) {
        unsigned vmask = 0u;
        size_t o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int64_t p = p0 + (int64_t)kk;
            if (p < ctx_hi) {
                const int sl = slot;
                if (++slot == ring_slots) slot = 0;
                if (tag[sl] == (ep | p)) {
                    vmask |= (1u << kk);
                    const size_t off = (size_t)sl * 32u;
                    if (kk == 0) o0 = off;
                    else if (kk == 1) o1 = off;
                    else if (kk == 2) o2 = off;
                    else o3 = off;
                }
            }
        }
        if (vmask != 0u) step_tile4(vmask, kring_h, vring_h, o0, o1, o2, o3);
    }

    const int j_hi = (is_causal != 0) ? (b + 1) : n_blk;
    for (int j0 = 0; j0 < j_hi; j0 += 4) {
        unsigned vmask = 0u;
        size_t o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int j = j0 + kk;
            if (j < j_hi) {
                vmask |= (1u << kk);
                const size_t off = ((size_t)j * (size_t)n_kv + (size_t)kvh) * 32u;
                if (kk == 0) o0 = off;
                else if (kk == 1) o1 = off;
                else if (kk == 2) o2 = off;
                else o3 = off;
            }
        }
        if (vmask != 0u) step_tile4(vmask, kblk4, vblk4, o0, o1, o2, o3);
    }

#if defined(__MUSA_ARCH__)
    const float inv_l = (l_sum > 0.0f) ? herd::musa_math::rcpf_fast(l_sum) : 0.0f;
#else
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
#endif
    float4* ao4 = reinterpret_cast<float4*>(
        ao + ((size_t)b * (size_t)n_heads + (size_t)qh) * 128u);
    ao4[lane] = make_float4(acc_o.x * inv_l, acc_o.y * inv_l, acc_o.z * inv_l, acc_o.w * inv_l);
}

__global__ void __launch_bounds__(128, 4)
fast_df2_gqa_attn_0spill_kernel(const float* __restrict__ q,
                                const float* __restrict__ kring, const float* __restrict__ vring,
                                const float* __restrict__ kblk, const float* __restrict__ vblk,
                                const int64_t* __restrict__ tag,
                                float* __restrict__ ao,
                                int64_t anchor_pos, int32_t epoch,
                                int ring_slots, int window, int n_heads, int n_kv,
                                int n_blk, int is_causal) {
    const int b = int(blockIdx.x);
    const int kvh = int(blockIdx.y);
    const int qgrp = int(blockIdx.z);
    const int tid = int(threadIdx.x);
    const int sub = tid >> 5;
    const int lane = tid & 31;
    const int gqa = n_heads / n_kv;
    const int qh = kvh * gqa + qgrp * 4 + sub;
    const float scale = fast_df2_rsqrtf(128.0f);
    const float4* q4 = reinterpret_cast<const float4*>(
        q + ((size_t)b * (size_t)n_heads + (size_t)qh) * 128u);
    const float4 qr = q4[lane];
    const float4 qv = make_float4(qr.x * scale, qr.y * scale, qr.z * scale, qr.w * scale);
    const int64_t s = anchor_pos;
    const int64_t q_pos = s + (int64_t)b;
    const int64_t win_lo =
        (window > 0 && (q_pos - (int64_t)(window - 1)) > 0) ? (q_pos - (int64_t)(window - 1)) : 0;
    const int64_t ctx_hi = s;
    const int64_t ep = static_cast<int64_t>(static_cast<uint32_t>(epoch)) << 32;
    const float4* kring_h = reinterpret_cast<const float4*>(
        kring + (size_t)kvh * (size_t)ring_slots * 128u);
    const float4* vring_h = reinterpret_cast<const float4*>(
        vring + (size_t)kvh * (size_t)ring_slots * 128u);
    const float4* kblk4 = reinterpret_cast<const float4*>(kblk);
    const float4* vblk4 = reinterpret_cast<const float4*>(vblk);
    __shared__ float s_red[4][4][32];
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float4 acc_o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    auto step_tile4 = [&](unsigned vmask, const float4* k_base, const float4* v_base,
                          size_t o0, size_t o1, size_t o2, size_t o3) {
        float dp0 = 0.0f, dp1 = 0.0f, dp2 = 0.0f, dp3 = 0.0f;
        if (vmask & 1u) { const float4 kv = k_base[o0 + (size_t)lane]; dp0 = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w))); }
        if (vmask & 2u) { const float4 kv = k_base[o1 + (size_t)lane]; dp1 = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w))); }
        if (vmask & 4u) { const float4 kv = k_base[o2 + (size_t)lane]; dp2 = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w))); }
        if (vmask & 8u) { const float4 kv = k_base[o3 + (size_t)lane]; dp3 = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w))); }
        s_red[sub][0][lane] = dp0; s_red[sub][1][lane] = dp1; s_red[sub][2][lane] = dp2; s_red[sub][3][lane] = dp3;
        __syncthreads();
        if (lane < 8) {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk)
                s_red[sub][kk][lane] = (s_red[sub][kk][lane] + s_red[sub][kk][lane + 8]) + (s_red[sub][kk][lane + 16] + s_red[sub][kk][lane + 24]);
        }
        __syncthreads();
        float sc0 = -INFINITY, sc1 = -INFINITY, sc2 = -INFINITY, sc3 = -INFINITY;
        if (vmask & 1u) sc0 = ((s_red[sub][0][0] + s_red[sub][0][1]) + (s_red[sub][0][2] + s_red[sub][0][3])) + ((s_red[sub][0][4] + s_red[sub][0][5]) + (s_red[sub][0][6] + s_red[sub][0][7]));
        if (vmask & 2u) sc1 = ((s_red[sub][1][0] + s_red[sub][1][1]) + (s_red[sub][1][2] + s_red[sub][1][3])) + ((s_red[sub][1][4] + s_red[sub][1][5]) + (s_red[sub][1][6] + s_red[sub][1][7]));
        if (vmask & 4u) sc2 = ((s_red[sub][2][0] + s_red[sub][2][1]) + (s_red[sub][2][2] + s_red[sub][2][3])) + ((s_red[sub][2][4] + s_red[sub][2][5]) + (s_red[sub][2][6] + s_red[sub][2][7]));
        if (vmask & 8u) sc3 = ((s_red[sub][3][0] + s_red[sub][3][1]) + (s_red[sub][3][2] + s_red[sub][3][3])) + ((s_red[sub][3][4] + s_red[sub][3][5]) + (s_red[sub][3][6] + s_red[sub][3][7]));
        __syncthreads();
        float tmax = m_max;
        if (vmask & 1u) tmax = fmaxf(tmax, sc0);
        if (vmask & 2u) tmax = fmaxf(tmax, sc1);
        if (vmask & 4u) tmax = fmaxf(tmax, sc2);
        if (vmask & 8u) tmax = fmaxf(tmax, sc3);
        const float alpha = (m_max == -INFINITY) ? 0.0f : fast_df2_expf(m_max - tmax);
        l_sum *= alpha; acc_o.x *= alpha; acc_o.y *= alpha; acc_o.z *= alpha; acc_o.w *= alpha;
        if (vmask & 1u) { const float pw = fast_df2_expf(sc0 - tmax); l_sum += pw; const float4 vv = v_base[o0 + (size_t)lane]; acc_o.x = fmaf(pw, vv.x, acc_o.x); acc_o.y = fmaf(pw, vv.y, acc_o.y); acc_o.z = fmaf(pw, vv.z, acc_o.z); acc_o.w = fmaf(pw, vv.w, acc_o.w); }
        if (vmask & 2u) { const float pw = fast_df2_expf(sc1 - tmax); l_sum += pw; const float4 vv = v_base[o1 + (size_t)lane]; acc_o.x = fmaf(pw, vv.x, acc_o.x); acc_o.y = fmaf(pw, vv.y, acc_o.y); acc_o.z = fmaf(pw, vv.z, acc_o.z); acc_o.w = fmaf(pw, vv.w, acc_o.w); }
        if (vmask & 4u) { const float pw = fast_df2_expf(sc2 - tmax); l_sum += pw; const float4 vv = v_base[o2 + (size_t)lane]; acc_o.x = fmaf(pw, vv.x, acc_o.x); acc_o.y = fmaf(pw, vv.y, acc_o.y); acc_o.z = fmaf(pw, vv.z, acc_o.z); acc_o.w = fmaf(pw, vv.w, acc_o.w); }
        if (vmask & 8u) { const float pw = fast_df2_expf(sc3 - tmax); l_sum += pw; const float4 vv = v_base[o3 + (size_t)lane]; acc_o.x = fmaf(pw, vv.x, acc_o.x); acc_o.y = fmaf(pw, vv.y, acc_o.y); acc_o.z = fmaf(pw, vv.z, acc_o.z); acc_o.w = fmaf(pw, vv.w, acc_o.w); }
        m_max = tmax;
    };
    int slot = 0;
    if (win_lo < ctx_hi) {
        const int64_t q_quo = win_lo / (int64_t)ring_slots;
        slot = int(win_lo - q_quo * (int64_t)ring_slots);
    }
    for (int64_t p0 = win_lo; p0 < ctx_hi; p0 += 4) {
        unsigned vmask = 0u; size_t o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int64_t p = p0 + (int64_t)kk;
            if (p < ctx_hi) {
                const int sl = slot;
                if (++slot == ring_slots) slot = 0;
                if (tag[sl] == (ep | p)) {
                    vmask |= (1u << kk);
                    const size_t off = (size_t)sl * 32u;
                    if (kk == 0) o0 = off; else if (kk == 1) o1 = off; else if (kk == 2) o2 = off; else o3 = off;
                }
            }
        }
        if (vmask != 0u) step_tile4(vmask, kring_h, vring_h, o0, o1, o2, o3);
    }
    const int j_hi = (is_causal != 0) ? (b + 1) : n_blk;
    for (int j0 = 0; j0 < j_hi; j0 += 4) {
        unsigned vmask = 0u; size_t o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int j = j0 + kk;
            if (j < j_hi) {
                vmask |= (1u << kk);
                const size_t off = ((size_t)j * (size_t)n_kv + (size_t)kvh) * 32u;
                if (kk == 0) o0 = off; else if (kk == 1) o1 = off; else if (kk == 2) o2 = off; else o3 = off;
            }
        }
        if (vmask != 0u) step_tile4(vmask, kblk4, vblk4, o0, o1, o2, o3);
    }
#if defined(__MUSA_ARCH__)
    const float inv_l = (l_sum > 0.0f) ? herd::musa_math::rcpf_fast(l_sum) : 0.0f;
#else
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
#endif
    float4* ao4 = reinterpret_cast<float4*>(ao + ((size_t)b * (size_t)n_heads + (size_t)qh) * 128u);
    ao4[lane] = make_float4(acc_o.x * inv_l, acc_o.y * inv_l, acc_o.z * inv_l, acc_o.w * inv_l);
}

__global__ void __launch_bounds__(128, 4)
fast_df2_gqa_attn_0spill_d_kernel(const float* __restrict__ q,
                                  const float* __restrict__ kring, const float* __restrict__ vring,
                                  const float* __restrict__ kblk, const float* __restrict__ vblk,
                                  const int64_t* __restrict__ tag,
                                  float* __restrict__ ao,
                                  const FastDf2DraftArgs* __restrict__ d_args,
                                  int ring_slots, int window, int n_heads, int n_kv,
                                  int n_blk, int is_causal) {
    fast_df2_gqa_attn_0spill_body(q, kring, vring, kblk, vblk, tag, ao,
                                  d_args->anchor_pos, d_args->epoch,
                                  ring_slots, window, n_heads, n_kv, n_blk, is_causal);
}

constexpr int kFastDf2AttnSplitK = 4;

// Wave X17-A: 4-way Split-K GQA Attention (128 CTAs = 4-CTA/MP on 32-MP MTT S80 for ctx >= 128).
// Identical 4-Q-head shared-KV float4 4-key-tile online-softmax engine (2,048 B SMEM, 0-shfl, 0-spill).
__device__ __forceinline__ void
fast_df2_gqa_attn_splitk_part_body(const float* __restrict__ q,
                                     const float* __restrict__ kring, const float* __restrict__ vring,
                                     const float* __restrict__ kblk, const float* __restrict__ vblk,
                                     const int64_t* __restrict__ tag,
                                     float* __restrict__ part_m, float* __restrict__ part_l,
                                     float* __restrict__ part_o,
                                     int64_t anchor_pos, int32_t epoch,
                                     int ring_slots, int window, int n_heads, int n_kv,
                                     int n_blk, int is_causal) {
    constexpr int kFastDf2AttnSplitK = 4;
    const int b = int(blockIdx.x);
    const int kvh = int(blockIdx.y);
    const int z = int(blockIdx.z);
    const int qgrp = z / kFastDf2AttnSplitK;
    const int sp = z - qgrp * kFastDf2AttnSplitK;
    const int tid = int(threadIdx.x);
    const int sub = tid >> 5;
    const int lane = tid & 31;
    const int gqa = n_heads / n_kv;
    const int qh = kvh * gqa + qgrp * 4 + sub;
    const float scale = fast_df2_rsqrtf(128.0f);

    const float4* q4 = reinterpret_cast<const float4*>(
        q + ((size_t)b * (size_t)n_heads + (size_t)qh) * 128u);
    const float4 qr = q4[lane];
    const float4 qv = make_float4(qr.x * scale, qr.y * scale, qr.z * scale, qr.w * scale);

    const int64_t s = anchor_pos;
    const int64_t q_pos = s + (int64_t)b;
    const int64_t win_lo =
        (window > 0 && (q_pos - (int64_t)(window - 1)) > 0) ? (q_pos - (int64_t)(window - 1)) : 0;
    const int64_t ctx_hi = s;
    const int64_t total_ctx = (ctx_hi > win_lo) ? (ctx_hi - win_lo) : 0;
    const int64_t per_sp = (total_ctx + kFastDf2AttnSplitK - 1) / kFastDf2AttnSplitK;
    const int64_t seg_lo = win_lo + (int64_t)sp * per_sp;
    const int64_t seg_hi_raw = seg_lo + per_sp;
    const int64_t seg_hi = (seg_hi_raw < ctx_hi) ? seg_hi_raw : ctx_hi;
    const int64_t ep = static_cast<int64_t>(static_cast<uint32_t>(epoch)) << 32;

    const float4* kring_h = reinterpret_cast<const float4*>(
        kring + (size_t)kvh * (size_t)ring_slots * 128u);
    const float4* vring_h = reinterpret_cast<const float4*>(
        vring + (size_t)kvh * (size_t)ring_slots * 128u);
    const float4* kblk4 = reinterpret_cast<const float4*>(kblk);
    const float4* vblk4 = reinterpret_cast<const float4*>(vblk);

    __shared__ float s_red[4][4][32];
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float4 acc_o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    auto step_tile4 = [&](unsigned vmask, const float4* k_base, const float4* v_base,
                          size_t o0, size_t o1, size_t o2, size_t o3) {
        float dp0 = 0.0f, dp1 = 0.0f, dp2 = 0.0f, dp3 = 0.0f;
        if (vmask & 1u) {
            const float4 kv = k_base[o0 + (size_t)lane];
            dp0 = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
        }
        if (vmask & 2u) {
            const float4 kv = k_base[o1 + (size_t)lane];
            dp1 = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
        }
        if (vmask & 4u) {
            const float4 kv = k_base[o2 + (size_t)lane];
            dp2 = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
        }
        if (vmask & 8u) {
            const float4 kv = k_base[o3 + (size_t)lane];
            dp3 = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
        }
        s_red[sub][0][lane] = dp0;
        s_red[sub][1][lane] = dp1;
        s_red[sub][2][lane] = dp2;
        s_red[sub][3][lane] = dp3;
        __syncthreads();
        if (lane < 8) {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                s_red[sub][kk][lane] = (s_red[sub][kk][lane] + s_red[sub][kk][lane + 8]) +
                                       (s_red[sub][kk][lane + 16] + s_red[sub][kk][lane + 24]);
            }
        }
        __syncthreads();
        float sc0 = -INFINITY, sc1 = -INFINITY, sc2 = -INFINITY, sc3 = -INFINITY;
        if (vmask & 1u) {
            sc0 = ((s_red[sub][0][0] + s_red[sub][0][1]) + (s_red[sub][0][2] + s_red[sub][0][3])) +
                  ((s_red[sub][0][4] + s_red[sub][0][5]) + (s_red[sub][0][6] + s_red[sub][0][7]));
        }
        if (vmask & 2u) {
            sc1 = ((s_red[sub][1][0] + s_red[sub][1][1]) + (s_red[sub][1][2] + s_red[sub][1][3])) +
                  ((s_red[sub][1][4] + s_red[sub][1][5]) + (s_red[sub][1][6] + s_red[sub][1][7]));
        }
        if (vmask & 4u) {
            sc2 = ((s_red[sub][2][0] + s_red[sub][2][1]) + (s_red[sub][2][2] + s_red[sub][2][3])) +
                  ((s_red[sub][2][4] + s_red[sub][2][5]) + (s_red[sub][2][6] + s_red[sub][2][7]));
        }
        if (vmask & 8u) {
            sc3 = ((s_red[sub][3][0] + s_red[sub][3][1]) + (s_red[sub][3][2] + s_red[sub][3][3])) +
                  ((s_red[sub][3][4] + s_red[sub][3][5]) + (s_red[sub][3][6] + s_red[sub][3][7]));
        }
        __syncthreads();

        float tmax = m_max;
        if (vmask & 1u) tmax = fmaxf(tmax, sc0);
        if (vmask & 2u) tmax = fmaxf(tmax, sc1);
        if (vmask & 4u) tmax = fmaxf(tmax, sc2);
        if (vmask & 8u) tmax = fmaxf(tmax, sc3);
        const float alpha = (m_max == -INFINITY) ? 0.0f : fast_df2_expf(m_max - tmax);
        l_sum *= alpha;
        acc_o.x *= alpha;
        acc_o.y *= alpha;
        acc_o.z *= alpha;
        acc_o.w *= alpha;
        if (vmask & 1u) {
            const float pw = fast_df2_expf(sc0 - tmax);
            l_sum += pw;
            const float4 vv = v_base[o0 + (size_t)lane];
            acc_o.x = fmaf(pw, vv.x, acc_o.x);
            acc_o.y = fmaf(pw, vv.y, acc_o.y);
            acc_o.z = fmaf(pw, vv.z, acc_o.z);
            acc_o.w = fmaf(pw, vv.w, acc_o.w);
        }
        if (vmask & 2u) {
            const float pw = fast_df2_expf(sc1 - tmax);
            l_sum += pw;
            const float4 vv = v_base[o1 + (size_t)lane];
            acc_o.x = fmaf(pw, vv.x, acc_o.x);
            acc_o.y = fmaf(pw, vv.y, acc_o.y);
            acc_o.z = fmaf(pw, vv.z, acc_o.z);
            acc_o.w = fmaf(pw, vv.w, acc_o.w);
        }
        if (vmask & 4u) {
            const float pw = fast_df2_expf(sc2 - tmax);
            l_sum += pw;
            const float4 vv = v_base[o2 + (size_t)lane];
            acc_o.x = fmaf(pw, vv.x, acc_o.x);
            acc_o.y = fmaf(pw, vv.y, acc_o.y);
            acc_o.z = fmaf(pw, vv.z, acc_o.z);
            acc_o.w = fmaf(pw, vv.w, acc_o.w);
        }
        if (vmask & 8u) {
            const float pw = fast_df2_expf(sc3 - tmax);
            l_sum += pw;
            const float4 vv = v_base[o3 + (size_t)lane];
            acc_o.x = fmaf(pw, vv.x, acc_o.x);
            acc_o.y = fmaf(pw, vv.y, acc_o.y);
            acc_o.z = fmaf(pw, vv.z, acc_o.z);
            acc_o.w = fmaf(pw, vv.w, acc_o.w);
        }
        m_max = tmax;
    };

    int slot = 0;
    if (seg_lo < seg_hi) {
        const int64_t q_quo = seg_lo / (int64_t)ring_slots;
        slot = int(seg_lo - q_quo * (int64_t)ring_slots);
    }
    for (int64_t p0 = seg_lo; p0 < seg_hi; p0 += 4) {
        unsigned vmask = 0u;
        size_t o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int64_t p = p0 + (int64_t)kk;
            if (p < seg_hi) {
                const int sl = slot;
                if (++slot == ring_slots) slot = 0;
                if (tag[sl] == (ep | p)) {
                    vmask |= (1u << kk);
                    const size_t off = (size_t)sl * 32u;
                    if (kk == 0) o0 = off;
                    else if (kk == 1) o1 = off;
                    else if (kk == 2) o2 = off;
                    else o3 = off;
                }
            }
        }
        if (vmask != 0u) step_tile4(vmask, kring_h, vring_h, o0, o1, o2, o3);
    }

    if (sp == kFastDf2AttnSplitK - 1) {
        const int j_hi = (is_causal != 0) ? (b + 1) : n_blk;
        for (int j0 = 0; j0 < j_hi; j0 += 4) {
            unsigned vmask = 0u;
            size_t o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int j = j0 + kk;
                if (j < j_hi) {
                    vmask |= (1u << kk);
                    const size_t off = ((size_t)j * (size_t)n_kv + (size_t)kvh) * 32u;
                    if (kk == 0) o0 = off;
                    else if (kk == 1) o1 = off;
                    else if (kk == 2) o2 = off;
                    else o3 = off;
                }
            }
            if (vmask != 0u) step_tile4(vmask, kblk4, vblk4, o0, o1, o2, o3);
        }
    }

    const size_t pidx = ((size_t)b * (size_t)n_heads + (size_t)qh) * (size_t)kFastDf2AttnSplitK + (size_t)sp;
    if (lane == 0) {
        part_m[pidx] = m_max;
        part_l[pidx] = l_sum;
    }
    float4* po4 = reinterpret_cast<float4*>(part_o + pidx * 128u);
    po4[lane] = acc_o;
}

__global__ void __launch_bounds__(128, 4)
fast_df2_gqa_attn_splitk_part_kernel(const float* __restrict__ q,
                                     const float* __restrict__ kring, const float* __restrict__ vring,
                                     const float* __restrict__ kblk, const float* __restrict__ vblk,
                                     const int64_t* __restrict__ tag,
                                     float* __restrict__ part_m, float* __restrict__ part_l,
                                     float* __restrict__ part_o,
                                     int64_t anchor_pos, int32_t epoch,
                                     int ring_slots, int window, int n_heads, int n_kv,
                                     int n_blk, int is_causal) {
    fast_df2_gqa_attn_splitk_part_body(q, kring, vring, kblk, vblk, tag, part_m, part_l, part_o,
                                       anchor_pos, epoch, ring_slots, window, n_heads, n_kv,
                                       n_blk, is_causal);
}

__global__ void __launch_bounds__(128, 4)
fast_df2_gqa_attn_splitk_part_d_kernel(const float* __restrict__ q,
                                       const float* __restrict__ kring, const float* __restrict__ vring,
                                       const float* __restrict__ kblk, const float* __restrict__ vblk,
                                       const int64_t* __restrict__ tag,
                                       float* __restrict__ part_m, float* __restrict__ part_l,
                                       float* __restrict__ part_o,
                                       const FastDf2DraftArgs* __restrict__ d_args,
                                       int ring_slots, int window, int n_heads, int n_kv,
                                       int n_blk, int is_causal) {
    fast_df2_gqa_attn_splitk_part_body(q, kring, vring, kblk, vblk, tag, part_m, part_l, part_o,
                                       d_args->anchor_pos, d_args->epoch, ring_slots, window, n_heads, n_kv,
                                       n_blk, is_causal);
}

__global__ void __launch_bounds__(128, 4)
fast_df2_gqa_attn_splitk_merge_kernel(const float* __restrict__ part_m,
                                      const float* __restrict__ part_l,
                                      const float* __restrict__ part_o,
                                      float* __restrict__ ao,
                                      int n_heads, int n_kv) {
    const int b = int(blockIdx.x);
    const int kvh = int(blockIdx.y);
    const int qgrp = int(blockIdx.z);
    const int tid = int(threadIdx.x);
    const int sub = tid >> 5;
    const int lane = tid & 31;
    const int gqa = n_heads / n_kv;
    const int qh = kvh * gqa + qgrp * 4 + sub;
    const size_t base = ((size_t)b * (size_t)n_heads + (size_t)qh) * (size_t)kFastDf2AttnSplitK;

    float ms[kFastDf2AttnSplitK];
    float ls[kFastDf2AttnSplitK];
    float m_all = -INFINITY;
#pragma unroll
    for (int sp = 0; sp < kFastDf2AttnSplitK; ++sp) {
        ms[sp] = part_m[base + (size_t)sp];
        ls[sp] = part_l[base + (size_t)sp];
        m_all = fmaxf(m_all, ms[sp]);
    }

    float l_tot = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (m_all != -INFINITY) {
#pragma unroll
        for (int sp = 0; sp < kFastDf2AttnSplitK; ++sp) {
            if (ms[sp] != -INFINITY && ls[sp] > 0.0f) {
                const float w = fast_df2_expf(ms[sp] - m_all);
                l_tot += w * ls[sp];
                const float4* po4 = reinterpret_cast<const float4*>(part_o + (base + (size_t)sp) * 128u);
                const float4 ov = po4[lane];
                acc.x = fmaf(w, ov.x, acc.x);
                acc.y = fmaf(w, ov.y, acc.y);
                acc.z = fmaf(w, ov.z, acc.z);
                acc.w = fmaf(w, ov.w, acc.w);
            }
        }
    }
#if defined(__MUSA_ARCH__)
    const float inv_l = (l_tot > 0.0f) ? herd::musa_math::rcpf_fast(l_tot) : 0.0f;
#else
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
#endif
    float4* ao4 = reinterpret_cast<float4*>(
        ao + ((size_t)b * (size_t)n_heads + (size_t)qh) * 128u);
    ao4[lane] = make_float4(acc.x * inv_l, acc.y * inv_l, acc.z * inv_l, acc.w * inv_l);
}

__global__ void __launch_bounds__(kFastDf2TopPartThreads)
fast_df2_topk16_part_kernel(const float* __restrict__ logits, int64_t n_vocab,
                            float* __restrict__ cval, int32_t* __restrict__ cidx) {
    __shared__ float sv[16][kFastDf2TopPartThreads];
    __shared__ int32_t si[16][kFastDf2TopPartThreads];
    __shared__ uint8_t s_head[kFastDf2TopPartThreads];

    const int row = int(blockIdx.x);
    const int blk = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int64_t cs = (n_vocab + (int64_t)kFastDf2TopBlocks - 1) / (int64_t)kFastDf2TopBlocks;
    const int64_t c0 = (int64_t)blk * cs;
    const int64_t c1 = (c0 + cs < n_vocab) ? (c0 + cs) : n_vocab;
    const float* lrow = logits + (size_t)row * (size_t)n_vocab;

#pragma unroll
    for (int j = 0; j < 16; ++j) {
        sv[j][tid] = -INFINITY;
        si[j][tid] = 0x7fffffff;
    }

    // Wave X17-A: Register-cached tail threshold filters >99.9% vocab with zero SMEM reads/writes;
    // cold insertion loop uses #pragma unroll 1 + single-instance float4 loop (V=151 -> <=48 VGPR).
    // Wave X22-B: Column-major sv[j][tid]/si[j][tid] removes 16-way bank conflict and single SMEM read.
    float thresh_v = -INFINITY;
    int32_t thresh_i = 0x7fffffff;
    auto consider = [&](float v, int32_t id) {
        if (!fast_df2_better_cand(v, id, thresh_v, thresh_i)) return;
        float cv = v;
        int32_t ci = id;
#pragma unroll 1
        for (int j = 0; j < 16; ++j) {
            const float cur_v = sv[j][tid];
            const int32_t cur_i = si[j][tid];
            if (fast_df2_better_cand(cv, ci, cur_v, cur_i)) {
                sv[j][tid] = cv;
                si[j][tid] = ci;
                cv = cur_v;
                ci = cur_i;
            }
        }
        thresh_v = sv[15][tid];
        thresh_i = si[15][tid];
    };

    const int64_t a0 = (c0 + 3) & ~int64_t(3);
    const int64_t a1 = c1 & ~int64_t(3);
    const bool aligned_row = ((reinterpret_cast<uintptr_t>(lrow) & 15u) == 0u) && (a0 < a1);
    if (aligned_row) {
        for (int64_t i = c0 + (int64_t)tid; i < a0; i += (int64_t)kFastDf2TopPartThreads) {
            consider(lrow[i], static_cast<int32_t>(i));
        }
        const float4* lrow4 = reinterpret_cast<const float4*>(lrow);
        const int64_t q0 = a0 >> 2;
        const int64_t q1 = a1 >> 2;
        for (int64_t q = q0 + (int64_t)tid; q < q1; q += (int64_t)kFastDf2TopPartThreads) {
            const float4 v4 = lrow4[q];
            const int32_t base_id = static_cast<int32_t>(q << 2);
            const float vals[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll 1
            for (int lane4 = 0; lane4 < 4; ++lane4) {
                consider(vals[lane4], base_id + lane4);
            }
        }
        for (int64_t i = a1 + (int64_t)tid; i < c1; i += (int64_t)kFastDf2TopPartThreads) {
            consider(lrow[i], static_cast<int32_t>(i));
        }
    } else {
        for (int64_t i = c0 + (int64_t)tid; i < c1; i += (int64_t)kFastDf2TopPartThreads) {
            consider(lrow[i], static_cast<int32_t>(i));
        }
    }
    __syncthreads();

    if (tid == 0) {
#pragma unroll
        for (int t = 0; t < kFastDf2TopPartThreads; ++t) s_head[t] = 0u;
        for (int k = 0; k < 16; ++k) {
            int win_t = 0;
            float wv = -INFINITY;
            int32_t wi = 0x7fffffff;
            for (int t = 0; t < kFastDf2TopPartThreads; ++t) {
                const int h = int(s_head[t]);
                if (h < 16) {
                    const float cv = sv[h][t];
                    const int32_t ci = si[h][t];
                    if (fast_df2_better_cand(cv, ci, wv, wi)) {
                        wv = cv;
                        wi = ci;
                        win_t = t;
                    }
                }
            }
            const size_t o = ((size_t)row * (size_t)kFastDf2TopBlocks + (size_t)blk) * 16u + (size_t)k;
            cval[o] = wv;
            cidx[o] = (wv == -INFINITY) ? -1 : wi;
            ++s_head[win_t];
        }
    }
}

// Wave X23-B: 256T 4-Cluster exact two-pass pigeonhole Top-16 partition kernel (0-ULP vs 32T kernel).
__global__ void __launch_bounds__(256, 4)
fast_df2_topk16_part_256t_kernel(const float* __restrict__ logits, int64_t n_vocab,
                                 float* __restrict__ cval, int32_t* __restrict__ cidx) {
    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    __shared__ float s_t32_v[32];
    __shared__ int32_t s_t32_i[32];
    __shared__ int32_t s_t32_w[32];
    __shared__ float s_prev_v;
    __shared__ int32_t s_prev_i;
    __shared__ int32_t s_win_t;
    static_assert(sizeof(s_v) + sizeof(s_i) + sizeof(s_t32_v) + sizeof(s_t32_i) + sizeof(s_t32_w) +
                          sizeof(s_prev_v) + sizeof(s_prev_i) + sizeof(s_win_t) <= 2560u,
                  "part256 SMEM must fit mp_21 4-Cluster cliff");

    const int row = int(blockIdx.x);
    const int blk = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int64_t cs = (n_vocab + (int64_t)kFastDf2TopBlocks - 1) / (int64_t)kFastDf2TopBlocks;
    const int64_t c0 = (int64_t)blk * cs;
    const int64_t c1 = (c0 + cs < n_vocab) ? (c0 + cs) : n_vocab;
    const float* lrow = logits + (size_t)row * (size_t)n_vocab;

    float bv = -INFINITY;
    int32_t bi = -1;
    for (int64_t i = c0 + (int64_t)tid; i < c1; i += (int64_t)kFastDf2TopPart256Threads) {
        const float v = lrow[i];
        const int32_t id = static_cast<int32_t>(i);
        if (fast_df2_better_cand(v, id, bv, bi)) {
            bv = v;
            bi = id;
        }
    }
    s_v[tid] = bv;
    s_i[tid] = bi;
    __syncthreads();

    if (tid < 32) {
        float tv = -INFINITY;
        int32_t ti = -1;
        int32_t tw = -1;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int idx = tid + m * 32;
            const float cv = s_v[idx];
            const int32_t ci = s_i[idx];
            if (fast_df2_better_cand(cv, ci, tv, ti)) {
                tv = cv;
                ti = ci;
                tw = idx;
            }
        }
        s_t32_v[tid] = tv;
        s_t32_i[tid] = ti;
        s_t32_w[tid] = tw;
    }
    __syncthreads();

#pragma unroll 1
    for (int k = 0; k < 16; ++k) {
        if (tid == 0) {
            float wv = -INFINITY;
            int32_t wi = -1;
            int32_t wt = -1;
#pragma unroll 1
            for (int g = 0; g < 32; ++g) {
                const float cv = s_t32_v[g];
                const int32_t ci = s_t32_i[g];
                if (fast_df2_better_cand(cv, ci, wv, wi)) {
                    wv = cv;
                    wi = ci;
                    wt = s_t32_w[g];
                }
            }
            const size_t o = ((size_t)row * (size_t)kFastDf2TopBlocks + (size_t)blk) * 16u + (size_t)k;
            cval[o] = wv;
            cidx[o] = (wv == -INFINITY) ? -1 : wi;
            s_prev_v = wv;
            s_prev_i = wi;
            s_win_t = (wi >= 0) ? wt : -1;
        }
        if (k + 1 < 16) {
            __syncthreads();
            const int win_t = s_win_t;
            if (win_t >= 0 && tid == win_t) {
                const float pv = s_prev_v;
                const int32_t pi = s_prev_i;
                float nbv = -INFINITY;
                int32_t nbi = -1;
                for (int64_t i = c0 + (int64_t)tid; i < c1; i += (int64_t)kFastDf2TopPart256Threads) {
                    const float v = lrow[i];
                    const int32_t id = static_cast<int32_t>(i);
                    if (fast_df2_better_cand(pv, pi, v, id) && fast_df2_better_cand(v, id, nbv, nbi)) {
                        nbv = v;
                        nbi = id;
                    }
                }
                s_v[tid] = nbv;
                s_i[tid] = nbi;
                const int g = tid & 31;
                float tv = -INFINITY;
                int32_t ti = -1;
                int32_t tw = -1;
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int idx = g + m * 32;
                    const float cv = s_v[idx];
                    const int32_t ci = s_i[idx];
                    if (fast_df2_better_cand(cv, ci, tv, ti)) {
                        tv = cv;
                        ti = ci;
                        tw = idx;
                    }
                }
                s_t32_v[g] = tv;
                s_t32_i[g] = ti;
                s_t32_w[g] = tw;
            }
            __syncthreads();
        }
    }
}

// Wave X26-B: 16-block 256T 4-Cluster exact Top-16 partition kernel (112 CTAs vs 448).
// Each thread tracks scalar top-2 in registers to promote without rescan on its first win.
__global__ void __launch_bounds__(256, 4)
fast_df2_topk16_part_256t_b16_kernel(const float* __restrict__ logits, int64_t n_vocab,
                                     float* __restrict__ cval, int32_t* __restrict__ cidx) {
    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    __shared__ float s_t32_v[32];
    __shared__ int32_t s_t32_i[32];
    __shared__ int32_t s_t32_w[32];
    __shared__ float s_prev_v;
    __shared__ int32_t s_prev_i;
    __shared__ int32_t s_win_t;
    static_assert(sizeof(s_v) + sizeof(s_i) + sizeof(s_t32_v) + sizeof(s_t32_i) + sizeof(s_t32_w) +
                          sizeof(s_prev_v) + sizeof(s_prev_i) + sizeof(s_win_t) <= 2560u,
                  "part256_b16 SMEM must fit mp_21 4-Cluster cliff");

    const int row = int(blockIdx.x);
    const int blk = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int64_t cs = (n_vocab + (int64_t)kFastDf2TopB16Blocks - 1) / (int64_t)kFastDf2TopB16Blocks;
    const int64_t c0 = (int64_t)blk * cs;
    const int64_t c1 = (c0 + cs < n_vocab) ? (c0 + cs) : n_vocab;
    const float* lrow = logits + (size_t)row * (size_t)n_vocab;

    float b0v = -INFINITY;
    float b1v = -INFINITY;
    int32_t b0i = -1;
    int32_t b1i = -1;
    auto push_cand = [&](float v, int32_t id) {
        if (fast_df2_better_cand(v, id, b0v, b0i)) {
            b1v = b0v;
            b1i = b0i;
            b0v = v;
            b0i = id;
        } else if (fast_df2_better_cand(v, id, b1v, b1i)) {
            b1v = v;
            b1i = id;
        }
    };

    const int64_t a0 = (c0 + 3) & ~int64_t(3);
    const int64_t a1 = c1 & ~int64_t(3);
    const bool aligned_row = ((reinterpret_cast<uintptr_t>(lrow) & 15u) == 0u) && (a0 < a1);
    auto visit_my_elems = [&](auto&& fn) {
        if (aligned_row) {
            for (int64_t i = c0 + (int64_t)tid; i < a0; i += (int64_t)kFastDf2TopPart256Threads) {
                fn(lrow[i], static_cast<int32_t>(i));
            }
            const float4* lrow4 = reinterpret_cast<const float4*>(lrow);
            const int64_t q0 = a0 >> 2;
            const int64_t q1 = a1 >> 2;
            for (int64_t q = q0 + (int64_t)tid; q < q1; q += (int64_t)kFastDf2TopPart256Threads) {
                const float4 v4 = lrow4[q];
                const int32_t base_id = static_cast<int32_t>(q << 2);
                fn(v4.x, base_id + 0);
                fn(v4.y, base_id + 1);
                fn(v4.z, base_id + 2);
                fn(v4.w, base_id + 3);
            }
            for (int64_t i = a1 + (int64_t)tid; i < c1; i += (int64_t)kFastDf2TopPart256Threads) {
                fn(lrow[i], static_cast<int32_t>(i));
            }
        } else {
            for (int64_t i = c0 + (int64_t)tid; i < c1; i += (int64_t)kFastDf2TopPart256Threads) {
                fn(lrow[i], static_cast<int32_t>(i));
            }
        }
    };
    visit_my_elems(push_cand);

    s_v[tid] = b0v;
    s_i[tid] = b0i;
    __syncthreads();

    bool second_cached = true;
    if (tid < 32) {
        float tv = -INFINITY;
        int32_t ti = -1;
        int32_t tw = -1;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int idx = tid + m * 32;
            const float cv = s_v[idx];
            const int32_t ci = s_i[idx];
            if (fast_df2_better_cand(cv, ci, tv, ti)) {
                tv = cv;
                ti = ci;
                tw = idx;
            }
        }
        s_t32_v[tid] = tv;
        s_t32_i[tid] = ti;
        s_t32_w[tid] = tw;
    }
    __syncthreads();

#pragma unroll 1
    for (int k = 0; k < 16; ++k) {
        if (tid == 0) {
            float wv = -INFINITY;
            int32_t wi = -1;
            int32_t wt = -1;
#pragma unroll 1
            for (int g = 0; g < 32; ++g) {
                const float cv = s_t32_v[g];
                const int32_t ci = s_t32_i[g];
                if (fast_df2_better_cand(cv, ci, wv, wi)) {
                    wv = cv;
                    wi = ci;
                    wt = s_t32_w[g];
                }
            }
            const size_t o = ((size_t)row * (size_t)kFastDf2TopB16Blocks + (size_t)blk) * 16u + (size_t)k;
            cval[o] = wv;
            cidx[o] = (wv == -INFINITY) ? -1 : wi;
            s_prev_v = wv;
            s_prev_i = wi;
            s_win_t = (wi >= 0) ? wt : -1;
        }
        if (k + 1 < 16) {
            __syncthreads();
            const int win_t = s_win_t;
            if (win_t >= 0 && tid == win_t) {
                const float pv = s_prev_v;
                const int32_t pi = s_prev_i;
                float nbv = -INFINITY;
                int32_t nbi = -1;
                if (second_cached) {
                    nbv = b1v;
                    nbi = b1i;
                    second_cached = false;
                } else {
                    visit_my_elems([&](float v, int32_t id) {
                        if (fast_df2_better_cand(pv, pi, v, id) && fast_df2_better_cand(v, id, nbv, nbi)) {
                            nbv = v;
                            nbi = id;
                        }
                    });
                }
                s_v[tid] = nbv;
                s_i[tid] = nbi;
                const int g = tid & 31;
                float tv = -INFINITY;
                int32_t ti = -1;
                int32_t tw = -1;
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int idx = g + m * 32;
                    const float cv = s_v[idx];
                    const int32_t ci = s_i[idx];
                    if (fast_df2_better_cand(cv, ci, tv, ti)) {
                        tv = cv;
                        ti = ci;
                        tw = idx;
                    }
                }
                s_t32_v[g] = tv;
                s_t32_i[g] = ti;
                s_t32_w[g] = tw;
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256)
fast_df2_topk16_merge_kernel(const float* __restrict__ cval, const int32_t* __restrict__ cidx,
                             float* __restrict__ val, int32_t* __restrict__ tok) {
    __shared__ float s_red_v[256];
    __shared__ int32_t s_red_i[256];
    __shared__ float s_win_v;
    __shared__ int32_t s_win_i;

    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    // Wave X22-B: 4 per-thread registers replace 8 KiB sv/si SMEM (10,268 B -> 2,056 B 4-Cluster).
    float rv[4];
    int32_t ri[4];
    const size_t base = (size_t)row * (size_t)kFastDf2TopCands;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int i = tid + m * 256;
        rv[m] = cval[base + (size_t)i];
        ri[m] = cidx[base + (size_t)i];
    }

    float prev_v = INFINITY;
    int32_t prev_id = -1;
    for (int k = 0; k < 16; ++k) {
        float bv = -INFINITY;
        int32_t bi = 0x7fffffff;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int32_t idx = ri[m];
            if (idx < 0) continue;
            const float v = rv[m];
            if (!((v < prev_v) || (v == prev_v && idx > prev_id))) continue;
            if (fast_df2_better_cand(v, idx, bv, bi)) {
                bv = v;
                bi = idx;
            }
        }
        s_red_v[tid] = bv;
        s_red_i[tid] = bi;
        __syncthreads();
        for (int st = 128; st >= 32; st >>= 1) {
            if (tid < st && fast_df2_better_cand(s_red_v[tid + st], s_red_i[tid + st], s_red_v[tid], s_red_i[tid])) {
                s_red_v[tid] = s_red_v[tid + st];
                s_red_i[tid] = s_red_i[tid + st];
            }
            __syncthreads();
        }
        if (tid == 0) {
            float wv = s_red_v[0];
            int32_t wi = s_red_i[0];
#pragma unroll 1
            for (int t = 1; t < 32; ++t) {
                if (fast_df2_better_cand(s_red_v[t], s_red_i[t], wv, wi)) {
                    wv = s_red_v[t];
                    wi = s_red_i[t];
                }
            }
            val[(size_t)row * 16u + (size_t)k] = wv;
            tok[(size_t)row * 16u + (size_t)k] = (wv == -INFINITY) ? 0 : wi;
            s_win_v = wv;
            s_win_i = wi;
        }
        __syncthreads();
        prev_v = s_win_v;
        prev_id = s_win_i;
    }
}

// Wave X26-B: 256-candidate 2-barrier-per-round 4-Cluster merge kernel for b16 partition output.
__global__ void __launch_bounds__(256, 4)
fast_df2_topk16_merge_b16_kernel(const float* __restrict__ cval, const int32_t* __restrict__ cidx,
                                 float* __restrict__ val, int32_t* __restrict__ tok) {
    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    __shared__ float s_t32_v[32];
    __shared__ int32_t s_t32_i[32];
    __shared__ int32_t s_t32_w[32];
    __shared__ int32_t s_win_t;
    static_assert(sizeof(s_v) + sizeof(s_i) + sizeof(s_t32_v) + sizeof(s_t32_i) +
                          sizeof(s_t32_w) + sizeof(s_win_t) <= 2560u,
                  "merge_b16 SMEM must fit mp_21 4-Cluster cliff");

    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const size_t base = (size_t)row * (size_t)kFastDf2TopB16Cands;
    const int32_t ci0 = cidx[base + (size_t)tid];
    const float cv0 = (ci0 >= 0) ? cval[base + (size_t)tid] : -INFINITY;
    s_v[tid] = cv0;
    s_i[tid] = (ci0 >= 0) ? ci0 : -1;
    __syncthreads();

    if (tid < 32) {
        float tv = -INFINITY;
        int32_t ti = -1;
        int32_t tw = -1;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int idx = tid + m * 32;
            const float cv = s_v[idx];
            const int32_t ci = s_i[idx];
            if (fast_df2_better_cand(cv, ci, tv, ti)) {
                tv = cv;
                ti = ci;
                tw = idx;
            }
        }
        s_t32_v[tid] = tv;
        s_t32_i[tid] = ti;
        s_t32_w[tid] = tw;
    }
    __syncthreads();

#pragma unroll 1
    for (int k = 0; k < 16; ++k) {
        if (tid == 0) {
            float wv = -INFINITY;
            int32_t wi = -1;
            int32_t wt = -1;
#pragma unroll 1
            for (int g = 0; g < 32; ++g) {
                const float cv = s_t32_v[g];
                const int32_t ci = s_t32_i[g];
                if (fast_df2_better_cand(cv, ci, wv, wi)) {
                    wv = cv;
                    wi = ci;
                    wt = s_t32_w[g];
                }
            }
            val[(size_t)row * 16u + (size_t)k] = wv;
            tok[(size_t)row * 16u + (size_t)k] = (wv == -INFINITY) ? 0 : wi;
            s_win_t = (wi >= 0) ? wt : -1;
        }
        if (k + 1 < 16) {
            __syncthreads();
            const int wt = s_win_t;
            if (wt >= 0 && tid == wt) {
                s_v[wt] = -INFINITY;
                s_i[wt] = -1;
                const int g = wt & 31;
                float tv = -INFINITY;
                int32_t ti = -1;
                int32_t tw = -1;
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int idx = g + m * 32;
                    const float cv = s_v[idx];
                    const int32_t ci = s_i[idx];
                    if (fast_df2_better_cand(cv, ci, tv, ti)) {
                        tv = cv;
                        ti = ci;
                        tw = idx;
                    }
                }
                s_t32_v[g] = tv;
                s_t32_i[g] = ti;
                s_t32_w[g] = tw;
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void
fast_df2_select_body(const float* __restrict__ hp, const float* __restrict__ unary,
                       const int32_t* __restrict__ tok,
                       const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb,
                       int rank, int rows, int64_t vocab_size,
                       float out_mult, float softcap, int32_t anchor_tok,
                       int32_t* __restrict__ out_tok, float* __restrict__ out_prob) {
    __shared__ float s_vp[256];
    __shared__ float s_red[256];
    __shared__ float s_sc[16];
    __shared__ int32_t s_prev;
    const int tid = int(threadIdx.x);
    if (rank != 256) return;
    if (tid == 0) {
        int32_t a = anchor_tok;
        if (a < 0 || (int64_t)a >= vocab_size) a = 0;
        s_prev = a;
    }
    __syncthreads();
    for (int i = 0; i < rows; ++i) {
        const int32_t prev = s_prev;
        const uint16_t pb = pred_cb[(size_t)prev * 256u + (size_t)tid];
        const float pv = __uint_as_float(static_cast<uint32_t>(pb) << 16);
        s_vp[tid] = pv * hp[(size_t)i * 256u + (size_t)tid];
        __syncthreads();
        const int j = tid >> 4;
        const int lane = tid & 15;
        const int32_t tj = tok[(size_t)i * 16u + (size_t)j];
        const bool valid = (tj >= 0) && ((int64_t)tj < vocab_size);
        float sum = 0.0f;
        if (valid) {
            const uint4* row_cb4 = reinterpret_cast<const uint4*>(succ_cb + (size_t)tj * 256u);
            const int d0 = lane * 16;
            const uint4 c0 = row_cb4[lane * 2 + 0];
            const uint4 c1 = row_cb4[lane * 2 + 1];
            auto acc_bf16_pair = [&](uint32_t p, int d) {
                sum = fmaf(__uint_as_float((p & 0xffffu) << 16), s_vp[d + 0], sum);
                sum = fmaf(__uint_as_float(p & 0xffff0000u), s_vp[d + 1], sum);
            };
            acc_bf16_pair(c0.x, d0 + 0);
            acc_bf16_pair(c0.y, d0 + 2);
            acc_bf16_pair(c0.z, d0 + 4);
            acc_bf16_pair(c0.w, d0 + 6);
            acc_bf16_pair(c1.x, d0 + 8);
            acc_bf16_pair(c1.y, d0 + 10);
            acc_bf16_pair(c1.z, d0 + 12);
            acc_bf16_pair(c1.w, d0 + 14);
        }
        s_red[tid] = sum;
        __syncthreads();
        if (lane == 0) {
            const float* rj = s_red + j * 16;
            const float dot = ((rj[0] + rj[1]) + (rj[2] + rj[3])) +
                              ((rj[4] + rj[5]) + (rj[6] + rj[7])) +
                              ((rj[8] + rj[9]) + (rj[10] + rj[11])) +
                              ((rj[12] + rj[13]) + (rj[14] + rj[15]));
            float sc = valid ? (unary[(size_t)i * 16u + (size_t)j] * out_mult + dot) : -INFINITY;
            if (valid && softcap > 0.0f) {
#if defined(__MUSA_ARCH__)
                float tx = sc * herd::musa_math::rcpf_fast(softcap);
                tx = fminf(fmaxf(tx, -10.0f), 10.0f);
                const float e2 = herd::musa_math::expf_fast(-2.0f * tx);
                sc = softcap * (2.0f * herd::musa_math::rcpf_fast(1.0f + e2) - 1.0f);
#else
                sc = softcap * tanhf(sc / softcap);
#endif
            }
            s_sc[j] = sc;
        }
        __syncthreads();
        if (tid == 0) {
            int bj = 0;
            float bv = s_sc[0];
            for (int k = 1; k < 16; ++k) {
                const int32_t tk_j = tok[(size_t)i * 16u + (size_t)k];
                const int32_t tk_bj = tok[(size_t)i * 16u + (size_t)bj];
                if (s_sc[k] > bv || (s_sc[k] == bv && tk_j < tk_bj)) {
                    bv = s_sc[k];
                    bj = k;
                }
            }
            float z = 0.0f;
            for (int k = 0; k < 16; ++k) {
                if (s_sc[k] != -INFINITY) z += fast_df2_expf(s_sc[k] - bv);
            }
            const int32_t ot = tok[(size_t)i * 16u + (size_t)bj];
            out_tok[i] = ot;
#if defined(__MUSA_ARCH__)
            out_prob[i] = (z > 0.0f) ? herd::musa_math::rcpf_fast(z) : 0.0f;
#else
            out_prob[i] = (z > 0.0f) ? (1.0f / z) : 0.0f;
#endif
            s_prev = (ot >= 0 && (int64_t)ot < vocab_size) ? ot : 0;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4)
fast_df2_select_kernel(const float* __restrict__ hp, const float* __restrict__ unary,
                       const int32_t* __restrict__ tok,
                       const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb,
                       int rank, int rows, int64_t vocab_size,
                       float out_mult, float softcap, int32_t anchor_tok,
                       int32_t* __restrict__ out_tok, float* __restrict__ out_prob) {
    fast_df2_select_body(hp, unary, tok, pred_cb, succ_cb, rank, rows, vocab_size,
                         out_mult, softcap, anchor_tok, out_tok, out_prob);
}

__global__ void __launch_bounds__(256, 4)
fast_df2_select_d_kernel(const float* __restrict__ hp, const float* __restrict__ unary,
                         const int32_t* __restrict__ tok,
                         const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb,
                         int rank, int rows, int64_t vocab_size,
                         float out_mult, float softcap, const FastDf2DraftArgs* __restrict__ d_args,
                         int32_t* __restrict__ out_tok, float* __restrict__ out_prob) {
    fast_df2_select_body(hp, unary, tok, pred_cb, succ_cb, rank, rows, vocab_size,
                         out_mult, softcap, d_args->anchor_tok, out_tok, out_prob);
}

__global__ void __launch_bounds__(256, 4)
fast_df2_scale_inplace_kernel(float* __restrict__ y, float scale, size_t n) {
    const size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i < n) y[i] *= scale;
}

__global__ void __launch_bounds__(256, 4)
fast_df2_head_f32_bf16_kernel(const uint8_t* __restrict__ w, int is_bf16,
                              const float* __restrict__ x, float* __restrict__ y,
                              int n_in, int n_out, int rows, float out_scale) {
    const int row_out = int(blockIdx.x);
    const int row_x = int(blockIdx.y);
    if (row_out >= n_out || row_x >= rows) return;
    const int tid = int(threadIdx.x);
    __shared__ float s_red[256];
    const float* xr = x + (size_t)row_x * (size_t)n_in;
    float acc = 0.0f;
    if (is_bf16 != 0) {
        const uint16_t* wr = reinterpret_cast<const uint16_t*>(w) + (size_t)row_out * (size_t)n_in;
        for (int i = tid; i < n_in; i += 256) {
            const float wv = __uint_as_float(static_cast<uint32_t>(wr[i]) << 16);
            acc = fmaf(wv, xr[i], acc);
        }
    } else {
        const float* wr = reinterpret_cast<const float*>(w) + (size_t)row_out * (size_t)n_in;
        for (int i = tid; i < n_in; i += 256) acc = fmaf(wr[i], xr[i], acc);
    }
    s_red[tid] = acc;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) s_red[tid] += s_red[tid + st];
        __syncthreads();
    }
    if (tid == 0) y[(size_t)row_x * (size_t)n_out + (size_t)row_out] = s_red[0] * out_scale;
}

} // namespace

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------
bool musa_fast_dflash2_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_FAST_DF2");
    if (!v || v[0] == '\0') return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-fast-df2] FATAL: invalid HERD_MUSA_FAST_DF2='%s' (expected unset, 0, or 1)\n", v);
    std::abort();
}

// Wave X19-D: Fail-closed toggle for U4 linear weights (default false for S80 A/B).
static inline bool musa_fast_df2_u4_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_FAST_DF2_U4");
    if (!v || v[0] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-fast-df2] FATAL: invalid HERD_MUSA_FAST_DF2_U4='%s' (expected unset, 0, or 1)\n", v);
    std::abort();
}

// Wave X19-D: Fail-closed segmented draft timing printout toggle.
static inline bool musa_fast_df2_prof_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_FAST_DF2_PROF");
    if (!v || v[0] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-fast-df2] FATAL: invalid HERD_MUSA_FAST_DF2_PROF='%s' (expected unset, 0, or 1)\n", v);
    std::abort();
}

// Wave X23-B: Fail-closed toggle for 256T 4-Cluster exact two-pass top-16 partition kernel (default true).
static inline bool musa_fast_df2_part256_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_FAST_DF2_PART256");
    if (!v || v[0] == '\0') return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-fast-df2] FATAL: invalid HERD_MUSA_FAST_DF2_PART256='%s' (expected unset, 0, or 1)\n", v);
    std::abort();
}

// Wave X26-B: Fail-closed toggle for 16-block 4-Cluster top-16 partition + 2-barrier merge (default true).
static inline bool musa_fast_df2_topk_b16_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_FAST_DF2_TOPK_B16");
    if (!v || v[0] == '\0') return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-fast-df2] FATAL: invalid HERD_MUSA_FAST_DF2_TOPK_B16='%s' (expected unset, 0, or 1)\n", v);
    std::abort();
}

// Wave X39-2: Fail-closed toggle for fused elementwise + compact U8 quant kernels (default true).
static inline bool musa_fast_df2_fuse_quant_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_FAST_DF2_FUSE_QUANT");
    if (!v || v[0] == '\0') return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-fast-df2] FATAL: invalid HERD_MUSA_FAST_DF2_FUSE_QUANT='%s' (expected unset, 0, or 1)\n", v);
    std::abort();
}

// Wave X50: Fail-closed toggle for per-32-element blockwise U8_G32 IMMA.
// Default OFF (opt-in =1): x55 S80 A/B showed per-row U8 is 1.34 ms/call faster (6.311 vs 7.651 ms)
// and higher acceptance on code (75.0% vs 71.2%) and doc288 (64.7% vs 62.9%); G32 only led on math.
static inline bool musa_fast_df2_g32_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_FAST_DF2_G32");
    if (!v || v[0] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-fast-df2] FATAL: invalid HERD_MUSA_FAST_DF2_G32='%s' (expected unset, 0, or 1)\n", v);
    std::abort();
}

// Wave X51: Fail-closed toggle for MUSA Graph capture of FastDF2 draft body.
// Default OFF: on mp_21, cudaGraphLaunch on df2_cs serializes against stage1 on e1->st_
// and regresses DF2_DUAL B=2 throughput from 127.21 -> 91.70 tok/s (-28%).
static inline bool musa_fast_df2_graph_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_FAST_DF2_GRAPH");
    if (!v || v[0] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-fast-df2] FATAL: invalid HERD_MUSA_FAST_DF2_GRAPH='%s' (expected unset, 0, or 1)\n", v);
    std::abort();
}

struct MusaFastDflash2::Impl {
    struct LayerW {
        ImmaU8Meta attn_conv_proj{};
        ImmaU8Meta mlp_conv_proj{};
        ImmaU8Meta qkv_proj{};
        ImmaU8Meta kv_proj{};
        ImmaU8Meta o_proj{};
        ImmaU8Meta gu_proj{};
        ImmaU8Meta down_proj{};
        ImmaU4DenseMeta attn_conv_proj_u4{};
        ImmaU4DenseMeta mlp_conv_proj_u4{};
        ImmaU4DenseMeta qkv_proj_u4{};
        ImmaU4DenseMeta o_proj_u4{};
        ImmaU4DenseMeta gu_proj_u4{};
        ImmaU4DenseMeta down_proj_u4{};
        const float* input_norm = nullptr;
        const float* post_attn_norm = nullptr;
        const float* q_norm = nullptr;
        const float* k_norm = nullptr;
        const float* attn_conv_base = nullptr;
        const float* mlp_conv_base = nullptr;
    };

    struct SharedWeights {
        int device = -1;
        bool use_u4 = false;
        bool use_u8_g32 = false;
        ImmaU8Meta fc_w{};
        ImmaU4DenseMeta fc_w_u4{};
        ImmaU8Meta sel_proj_w{};
        const float* hidden_norm = nullptr;
        const float* final_norm = nullptr;
        const uint16_t* pred_cb = nullptr;
        const uint16_t* succ_cb = nullptr;
        std::vector<LayerW> layers;
        double* d_rope_inv = nullptr;

        bool bound_embed = false;
        std::function<void(int32_t, float*)> host_embed_fn;
        float* d_mask_emb = nullptr;

        bool bound_head = false;
        bool head_is_u3 = false;
        ImmaU4DenseMeta head_u4{};
        const void* head_w = nullptr;
        uint32_t head_type = 0;
        int64_t head_rows = 0;
        float head_scale = 1.0f;

        size_t vram = 0;
        std::vector<void*> owned_dev;

        bool alloc_dev(void*& out_ptr, size_t bytes, std::string& err, const char* what) {
            if (bytes == 0) bytes = 16;
            void* p = nullptr;
            if (cudaMalloc(&p, bytes) != cudaSuccess) {
                (void)cudaGetLastError();
                err = std::string("MusaFastDflash2: cudaMalloc failed for ") + what;
                return false;
            }
            owned_dev.push_back(p);
            vram += bytes;
            out_ptr = p;
            return true;
        }

        template <class T>
        bool alloc_typed(T*& out_ptr, size_t count, std::string& err, const char* what) {
            void* p = nullptr;
            if (!alloc_dev(p, count * sizeof(T), err, what)) return false;
            out_ptr = static_cast<T*>(p);
            return true;
        }

        ~SharedWeights() {
            if (owned_dev.empty()) return;
            int prev_dev = 0;
            bool have_prev = false;
            if (device >= 0 && cudaGetDevice(&prev_dev) == cudaSuccess) {
                have_prev = true;
                (void)cudaSetDevice(device);
            }
            for (size_t i = 0; i < owned_dev.size(); ++i) {
                if (owned_dev[i]) (void)cudaFree(owned_dev[i]);
            }
            owned_dev.clear();
            (void)cudaGetLastError();
            if (have_prev) (void)cudaSetDevice(prev_dev);
        }
    };

    std::shared_ptr<SharedWeights> shared;
    bool owns_shared_vram = false;

    MusaFastDflash2Config cfg;
    int device = -1;
    bool loaded = false;
    bool bound_embed = false;
    bool bound_head = false;

    float* h_anchor_emb = nullptr;
    float* d_anchor_emb = nullptr;
    int32_t* h_out_tok = nullptr;
    float* h_out_prob = nullptr;
#if defined(CUDART_VERSION)
    FastDf2DraftArgs* h_draft_args = nullptr;
    FastDf2DraftArgs* d_draft_args = nullptr;
    cudaGraphExec_t draft_exec[2][7] = {};
    bool draft_graph_disabled = false;
#endif

    uint8_t* xq_head = nullptr;
    size_t xq_head_bytes = 0;
    float* logits = nullptr;
    size_t logits_bytes = 0;

    void* scratch = nullptr;
    size_t scratch_bytes = 0;
    float* h = nullptr;
    float* xn = nullptr;
    float* xc = nullptr;
    float* dyn = nullptr;
    float* qkv = nullptr;
    float* v = nullptr;
    float* qn = nullptr;
    float* kblk = nullptr;
    float* ao = nullptr;
    float* attn_part_m = nullptr;
    float* attn_part_l = nullptr;
    float* attn_part_o = nullptr;
    float* o = nullptr;
    float* gu = nullptr;
    float* swi = nullptr;
    float* mlp = nullptr;
    float* fcy = nullptr;
    float* hctx = nullptr;
    float* kv_ctx = nullptr;
    float* fn = nullptr;
    float* kring[8] = {};
    float* vring[8] = {};
    int64_t* tag = nullptr;
    float* rt_ctx = nullptr;
    float* rt_blk = nullptr;
    int32_t* out_tok = nullptr;
    float* out_prob = nullptr;
    uint8_t* top_scratch = nullptr;
    float* topval = nullptr;
    int32_t* toptok = nullptr;
    float* hsel = nullptr;

    uint32_t epoch = 0;
    cudaStream_t cs = nullptr;
    cudaEvent_t ev_wait = nullptr;
    cudaEvent_t ev_done = nullptr;
    bool draft_inflight = false;
    int inflight_ndraft = 0;
    bool async_enqueue_only = false;
    size_t slot_vram = 0;
    std::vector<void*> owned_dev;
    std::vector<void*> owned_host;

    bool alloc_dev(void*& out_ptr, size_t bytes, std::string& err, const char* what) {
        if (bytes == 0) bytes = 16;
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            err = std::string("MusaFastDflash2: cudaMalloc failed for ") + what;
            return false;
        }
        owned_dev.push_back(p);
        slot_vram += bytes;
        out_ptr = p;
        return true;
    }

    template <class T>
    bool alloc_typed(T*& out_ptr, size_t count, std::string& err, const char* what) {
        void* p = nullptr;
        if (!alloc_dev(p, count * sizeof(T), err, what)) return false;
        out_ptr = static_cast<T*>(p);
        return true;
    }

    template <class T>
    bool alloc_host_typed(T*& out_ptr, size_t count, std::string& err, const char* what) {
        void* p = nullptr;
        if (cudaMallocHost(&p, count * sizeof(T)) != cudaSuccess) {
            (void)cudaGetLastError();
            err = std::string("MusaFastDflash2: cudaMallocHost failed for ") + what;
            return false;
        }
        owned_host.push_back(p);
        out_ptr = static_cast<T*>(p);
        return true;
    }

    bool alloc_slot_buffers(int64_t logits_head_rows, std::string& err) {
        Impl& im = *this;
        const MusaFastDflash2Config& C = im.cfg;
        const int N = C.hidden_size;
        const int I = C.intermediate_size;
        const int L = C.num_layers;
        const int HQ = C.num_heads * C.head_dim;
        const int KV = C.num_kv_heads * C.head_dim;
        const int TAP_N = static_cast<int>(C.tap_layers.size()) * N;
        const int DYN_R = 2 * C.conv_kernel_size * (N / C.conv_group_size);
        const int B = C.block_size;

        if (!im.cs) {
            if (cudaStreamCreateWithFlags(&im.cs, cudaStreamNonBlocking) != cudaSuccess) {
                (void)cudaGetLastError();
                err = "MusaFastDflash2: failed creating internal stream";
                return false;
            }
        }
        if (!im.ev_wait) {
            if (cudaEventCreateWithFlags(&im.ev_wait, cudaEventDisableTiming) != cudaSuccess) {
                (void)cudaGetLastError();
                err = "MusaFastDflash2: failed creating ev_wait";
                return false;
            }
        }
        if (!im.ev_done) {
            if (cudaEventCreateWithFlags(&im.ev_done, cudaEventDisableTiming) != cudaSuccess) {
                (void)cudaGetLastError();
                err = "MusaFastDflash2: failed creating ev_done";
                return false;
            }
        }

        if (!im.alloc_host_typed<float>(im.h_anchor_emb, static_cast<size_t>(N), err, "h_anchor_emb")) return false;
        if (!im.alloc_host_typed<int32_t>(im.h_out_tok, 16u, err, "h_out_tok")) return false;
        if (!im.alloc_host_typed<float>(im.h_out_prob, 16u, err, "h_out_prob")) return false;
        if (!im.alloc_typed<float>(im.d_anchor_emb, static_cast<size_t>(N), err, "d_anchor_emb")) return false;
#if defined(CUDART_VERSION)
        if (!im.alloc_host_typed<FastDf2DraftArgs>(im.h_draft_args, 1u, err, "h_draft_args")) return false;
        if (!im.alloc_typed<FastDf2DraftArgs>(im.d_draft_args, 1u, err, "d_draft_args")) return false;
#endif

        const size_t scratch_per_row = std::max(
            imma_compact_x_bytes(TAP_N, MusaFastDflash2::kMaxRows),
            std::max(imma_compact_x_bytes(I, MusaFastDflash2::kMaxRows),
                     imma_compact_x_bytes(N, MusaFastDflash2::kMaxRows)));
        const size_t scratch_g32 = std::max(
            fast_df2_u8g32_x_bytes(TAP_N, MusaFastDflash2::kMaxRows),
            std::max(fast_df2_u8g32_x_bytes(I, MusaFastDflash2::kMaxRows),
                     fast_df2_u8g32_x_bytes(N, MusaFastDflash2::kMaxRows)));
        const size_t scratch_need = std::max(scratch_per_row, scratch_g32);
        if (scratch_need == 0) {
            err = "MusaFastDflash2: invalid scratch size";
            return false;
        }
        im.scratch_bytes = scratch_need;
        void* sp = nullptr;
        if (!im.alloc_dev(sp, scratch_need, err, "scratch")) return false;
        im.scratch = sp;

        auto alloc_floats = [&](float*& ptr, size_t count, const char* what) -> bool {
            return im.alloc_typed<float>(ptr, count, err, what);
        };
        if (!alloc_floats(im.h, static_cast<size_t>(B) * static_cast<size_t>(N), "h")) return false;
        if (!alloc_floats(im.xn, static_cast<size_t>(B) * static_cast<size_t>(N), "xn")) return false;
        if (!alloc_floats(im.xc, static_cast<size_t>(B) * static_cast<size_t>(N), "xc")) return false;
        if (!alloc_floats(im.dyn, static_cast<size_t>(B) * static_cast<size_t>(DYN_R), "dyn")) return false;
        if (!alloc_floats(im.qkv, static_cast<size_t>(B) * static_cast<size_t>(HQ + 2 * KV), "qkv")) return false;
        if (!alloc_floats(im.qn, static_cast<size_t>(B) * static_cast<size_t>(HQ), "qn")) return false;
        if (!alloc_floats(im.ao, static_cast<size_t>(B) * static_cast<size_t>(HQ), "ao")) return false;
        const size_t sp_heads = static_cast<size_t>(B) * static_cast<size_t>(C.num_heads) *
                                static_cast<size_t>(kFastDf2AttnSplitK);
        if (!alloc_floats(im.attn_part_m, sp_heads, "attn_part_m")) return false;
        if (!alloc_floats(im.attn_part_l, sp_heads, "attn_part_l")) return false;
        if (!alloc_floats(im.attn_part_o, sp_heads * 128u, "attn_part_o")) return false;
        if (!alloc_floats(im.v, static_cast<size_t>(B) * static_cast<size_t>(KV), "v")) return false;
        if (!alloc_floats(im.kblk, static_cast<size_t>(B) * static_cast<size_t>(KV), "kblk")) return false;
        if (!alloc_floats(im.kv_ctx, static_cast<size_t>(MusaFastDflash2::kMaxRows) * static_cast<size_t>(2 * KV),
                          "kv_ctx")) {
            return false;
        }
        if (!alloc_floats(im.o, static_cast<size_t>(B) * static_cast<size_t>(N), "o")) return false;
        if (!alloc_floats(im.gu, static_cast<size_t>(B) * static_cast<size_t>(2 * I), "gu")) return false;
        if (!alloc_floats(im.swi, static_cast<size_t>(B) * static_cast<size_t>(I), "swi")) return false;
        if (!alloc_floats(im.mlp, static_cast<size_t>(B) * static_cast<size_t>(N), "mlp")) return false;
        if (!alloc_floats(im.fcy, static_cast<size_t>(MusaFastDflash2::kMaxRows) * static_cast<size_t>(N), "fcy")) {
            return false;
        }
        if (!alloc_floats(im.hctx, static_cast<size_t>(MusaFastDflash2::kMaxRows) * static_cast<size_t>(N), "hctx")) {
            return false;
        }
        if (!alloc_floats(im.fn, static_cast<size_t>(B) * static_cast<size_t>(N), "fn")) return false;
        if (!alloc_floats(im.rt_ctx, static_cast<size_t>(MusaFastDflash2::kMaxRows) * 128u, "rt_ctx")) return false;
        if (!alloc_floats(im.rt_blk, static_cast<size_t>(MusaFastDflash2::kMaxRows) * 128u, "rt_blk")) return false;

        const size_t ring_elems = static_cast<size_t>(MusaFastDflash2::kRing) * static_cast<size_t>(C.num_kv_heads) *
                                  static_cast<size_t>(C.head_dim);
        for (int l = 0; l < L; ++l) {
            if (!alloc_floats(im.kring[l], ring_elems, "kring")) return false;
            if (!alloc_floats(im.vring[l], ring_elems, "vring")) return false;
        }
        if (!im.alloc_typed<int64_t>(im.tag, static_cast<size_t>(MusaFastDflash2::kRing), err, "tag")) return false;
        if (cudaMemset(im.tag, 0xff, static_cast<size_t>(MusaFastDflash2::kRing) * sizeof(int64_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            err = "MusaFastDflash2: cudaMemset tag failed";
            return false;
        }

        if (!im.alloc_typed<int32_t>(im.out_tok, 16u, err, "out_tok")) return false;
        if (!im.alloc_typed<float>(im.out_prob, 16u, err, "out_prob")) return false;
        if (!im.alloc_typed<uint8_t>(
                im.top_scratch,
                static_cast<size_t>(MusaFastDflash2::kMaxDrafts) * static_cast<size_t>(kFastDf2TopCands) *
                    (sizeof(float) + sizeof(int32_t)),
                err, "top_scratch")) {
            return false;
        }
        if (!alloc_floats(im.topval, static_cast<size_t>(MusaFastDflash2::kMaxDrafts) * 16u, "topval")) return false;
        if (!im.alloc_typed<int32_t>(im.toptok, static_cast<size_t>(MusaFastDflash2::kMaxDrafts) * 16u, err,
                                     "toptok")) {
            return false;
        }
        if (!alloc_floats(im.hsel, static_cast<size_t>(MusaFastDflash2::kMaxDrafts) * 256u, "hsel")) return false;
        im.xq_head_bytes = strata::kernels::native_q8_1_bytes(N, MusaFastDflash2::kMaxDrafts);
        if (im.xq_head_bytes == 0) {
            err = "MusaFastDflash2: invalid native_q8_1_bytes";
            return false;
        }
        if (!im.alloc_typed<uint8_t>(im.xq_head, im.xq_head_bytes, err, "xq_head")) return false;

        if (logits_head_rows > 0) {
            const size_t lb = static_cast<size_t>(MusaFastDflash2::kMaxDrafts) *
                              static_cast<size_t>(logits_head_rows) * sizeof(float);
            void* lp = nullptr;
            if (!im.alloc_dev(lp, lb, err, "logits")) return false;
            im.logits = static_cast<float*>(lp);
            im.logits_bytes = lb;
        }
        return true;
    }

    bool ingest_context(const float* taps_dev, int64_t n, int64_t pos0, cudaStream_t st, std::string& err) {
        if (!shared) {
            err = "MusaFastDflash2: missing shared weights";
            return false;
        }
        const SharedWeights& sw = *shared;
        const int N = cfg.hidden_size;
        const int tap_n = static_cast<int>(cfg.tap_layers.size()) * N;
        if (cfg.use_sliding_window && n > cfg.sliding_window) {
            const int64_t skip = n - cfg.sliding_window;
            taps_dev += skip * static_cast<int64_t>(tap_n);
            pos0 += skip;
            n -= skip;
        }
        const int kv_heads = cfg.num_kv_heads;
        const float eps = cfg.rms_norm_eps;
        int64_t off = 0;
        while (off < n) {
            const int m = static_cast<int>(std::min<int64_t>(static_cast<int64_t>(MusaFastDflash2::kMaxRows), n - off));
            const float* src = taps_dev + off * static_cast<int64_t>(tap_n);
            if (sw.use_u8_g32) {
                uint32_t* x_u32 = nullptr;
                FastDf2G32Meta* x_meta = nullptr;
                if (!fast_df2_quant_u8g32(src, tap_n, m, scratch, scratch_bytes, st, x_u32, x_meta)) {
                    err = "MusaFastDflash2: context g32 quant failed";
                    return false;
                }
                if (!fast_df2_u8g32_decode_prequant(sw.fc_w, x_u32, x_meta, tap_n, m, fcy, st, 1.0f)) {
                    err = "MusaFastDflash2: context g32 fc failed";
                    return false;
                }
                if (N == 2048) {
                    const size_t codes_b = imma_align16(static_cast<size_t>(m) * static_cast<size_t>(N));
                    auto* base = static_cast<uint8_t*>(scratch);
                    x_u32 = reinterpret_cast<uint32_t*>(base);
                    x_meta = reinterpret_cast<FastDf2G32Meta*>(base + codes_b);
                    fast_df2_rms_norm_quant_u8g32_kernel<<<m, 256, 0, st>>>(
                        fcy, sw.hidden_norm, hctx, x_u32, x_meta, N, eps);
                } else {
                    fast_df2_rms_norm_kernel<<<m, 256, 0, st>>>(fcy, sw.hidden_norm, hctx, N, eps);
                    if (!fast_df2_quant_u8g32(hctx, N, m, scratch, scratch_bytes, st, x_u32, x_meta)) {
                        err = "MusaFastDflash2: context hctx g32 quant failed";
                        return false;
                    }
                }
                fast_df2_rope_table_kernel<<<m, 64, 0, st>>>(pos0 + off, m, sw.d_rope_inv, rt_ctx);
                for (int l = 0; l < cfg.num_layers; ++l) {
                    const auto& L = sw.layers[static_cast<size_t>(l)];
                    if (!fast_df2_u8g32_decode_prequant(L.kv_proj, x_u32, x_meta, N, m, kv_ctx, st, 1.0f)) {
                        err = "MusaFastDflash2: context kv g32 proj failed";
                        return false;
                    }
                    fast_df2_kv_ring_write_fused_kernel<<<dim3(m, kv_heads), 128, 0, st>>>(
                        kv_ctx, L.k_norm, rt_ctx, kring[l], vring[l], (l == 0) ? tag : nullptr, pos0 + off,
                        static_cast<int32_t>(epoch), MusaFastDflash2::kRing, kv_heads, eps);
                }
            } else {
                ImmaCompactX cx{};
                if (!imma_quant_compact_u8(src, nullptr, tap_n, m, scratch, scratch_bytes, st, &cx)) {
                    err = "MusaFastDflash2: context quant failed";
                    return false;
                }
                if (sw.use_u4) {
                    if (!imma_u4_dense_decode_prequant(sw.fc_w_u4, cx, fcy, st, 1.0f)) {
                        err = "MusaFastDflash2: context fc failed";
                        return false;
                    }
                } else if (!imma_u8_decode_prequant(sw.fc_w, cx, fcy, st, 1.0f)) {
                    err = "MusaFastDflash2: context fc failed";
                    return false;
                }
                if (N == 2048) {
                    const size_t need = imma_compact_x_bytes(N, m);
                    if (!scratch || need == 0 || need > scratch_bytes) {
                        err = "MusaFastDflash2: scratch buffer too small for context fused ImmaCompactX";
                        return false;
                    }
                    const size_t codes_b = imma_align16(static_cast<size_t>(m) * static_cast<size_t>(N));
                    const size_t scales_b = imma_align16(static_cast<size_t>(m) * sizeof(float));
                    auto* base = static_cast<uint8_t*>(scratch);
                    auto* dst_u32 = reinterpret_cast<uint32_t*>(base);
                    auto* dst_scales = reinterpret_cast<float*>(base + codes_b);
                    auto* dst_sums = reinterpret_cast<uint32_t*>(base + codes_b + scales_b);
                    cx.x_u32 = dst_u32;
                    cx.x_scales = dst_scales;
                    cx.x_sums = dst_sums;
                    cx.n_in = N;
                    cx.rows = m;
                    fast_df2_rms_norm_quant_u8_kernel<<<m, 256, 0, st>>>(
                        fcy, sw.hidden_norm, hctx, dst_u32, dst_scales, dst_sums, N, eps);
                } else {
                    fast_df2_rms_norm_kernel<<<m, 256, 0, st>>>(fcy, sw.hidden_norm, hctx, N, eps);
                    if (!imma_quant_compact_u8(hctx, nullptr, N, m, scratch, scratch_bytes, st, &cx)) {
                        err = "MusaFastDflash2: context hctx quant failed";
                        return false;
                    }
                }
                fast_df2_rope_table_kernel<<<m, 64, 0, st>>>(pos0 + off, m, sw.d_rope_inv, rt_ctx);
                for (int l = 0; l < cfg.num_layers; ++l) {
                    const auto& L = sw.layers[static_cast<size_t>(l)];
                    if (!imma_u8_decode_prequant(L.kv_proj, cx, kv_ctx, st, 1.0f)) {
                        err = "MusaFastDflash2: context kv proj failed";
                        return false;
                    }
                    fast_df2_kv_ring_write_fused_kernel<<<dim3(m, kv_heads), 128, 0, st>>>(
                        kv_ctx, L.k_norm, rt_ctx, kring[l], vring[l], (l == 0) ? tag : nullptr, pos0 + off,
                        static_cast<int32_t>(epoch), MusaFastDflash2::kRing, kv_heads, eps);
                }
            }
            const cudaError_t le = cudaGetLastError();
            if (le != cudaSuccess) {
                err = std::string("MusaFastDflash2: context kernel launch failed: ") + cudaGetErrorString(le);
                return false;
            }
            off += static_cast<int64_t>(m);
        }
        return true;
    }
};

MusaFastDflash2::MusaFastDflash2() : impl_(new Impl()) {}

MusaFastDflash2::~MusaFastDflash2() {
    release();
    delete slot1_impl_;
    slot1_impl_ = nullptr;
    delete impl_;
    impl_ = nullptr;
}

void MusaFastDflash2::release_impl_resources_(Impl& im) noexcept {
    int prev_dev = 0;
    bool have_prev = false;
    if (im.device >= 0 && cudaGetDevice(&prev_dev) == cudaSuccess) {
        have_prev = true;
        (void)cudaSetDevice(im.device);
    }
    if (im.draft_inflight && im.ev_done) {
        if (cudaEventSynchronize(im.ev_done) != cudaSuccess) (void)cudaGetLastError();
        im.draft_inflight = false;
        im.inflight_ndraft = 0;
    }
    if (im.cs && cudaStreamSynchronize(im.cs) != cudaSuccess) (void)cudaGetLastError();
#if defined(CUDART_VERSION)
    for (int sk = 0; sk < 2; ++sk) {
        for (int k = 0; k < 7; ++k) {
            if (im.draft_exec[sk][k]) {
                (void)cudaGraphExecDestroy(im.draft_exec[sk][k]);
                im.draft_exec[sk][k] = nullptr;
            }
        }
    }
#endif
    for (size_t i = 0; i < im.owned_dev.size(); ++i) {
        if (im.owned_dev[i]) (void)cudaFree(im.owned_dev[i]);
    }
    im.owned_dev.clear();
    for (size_t i = 0; i < im.owned_host.size(); ++i) {
        if (im.owned_host[i]) (void)cudaFreeHost(im.owned_host[i]);
    }
    im.owned_host.clear();
    if (im.ev_wait) {
        (void)cudaEventDestroy(im.ev_wait);
        im.ev_wait = nullptr;
    }
    if (im.ev_done) {
        (void)cudaEventDestroy(im.ev_done);
        im.ev_done = nullptr;
    }
    if (im.cs) {
        (void)cudaStreamDestroy(im.cs);
        im.cs = nullptr;
    }
    im.shared.reset();
    im.logits = nullptr;
    im.logits_bytes = 0;
    (void)cudaGetLastError();
    if (have_prev) (void)cudaSetDevice(prev_dev);
}

bool MusaFastDflash2::sync_slot1_from_shared_(std::string& err) {
    if (!impl_ || !impl_->loaded || !impl_->shared) {
        err = "MusaFastDflash2: not loaded";
        return false;
    }
    if (!slot1_impl_) return true;
    Impl& base = *impl_;
    Impl& s1 = *slot1_impl_;
    if (s1.draft_inflight) {
        err = "MusaFastDflash2: cannot sync slot 1 while a draft is inflight";
        return false;
    }
    s1.cfg = base.cfg;
    s1.device = base.device;
    s1.shared = base.shared;
    s1.owns_shared_vram = false;
    s1.loaded = true;
    s1.bound_embed = base.shared->bound_embed;
    s1.bound_head = base.shared->bound_head;
    if (!base.shared->bound_head || base.shared->head_rows <= 0) return true;
    const size_t need_bytes = static_cast<size_t>(kMaxDrafts) *
                              static_cast<size_t>(base.shared->head_rows) * sizeof(float);
    if (s1.logits && s1.logits_bytes >= need_bytes) return true;
    int prev_dev = 0;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (cudaSetDevice(base.device) != cudaSuccess) {
        (void)cudaGetLastError();
        err = "MusaFastDflash2: cudaSetDevice failed";
        return false;
    }
    struct FastDf2DevRestore {
        bool ok;
        int dev;
        ~FastDf2DevRestore() {
            if (ok) (void)cudaSetDevice(dev);
        }
    } restore{have_prev, prev_dev};
    if (s1.logits) {
        for (size_t i = 0; i < s1.owned_dev.size(); ++i) {
            if (s1.owned_dev[i] == s1.logits) {
                (void)cudaFree(s1.logits);
                s1.owned_dev[i] = nullptr;
                break;
            }
        }
        if (s1.slot_vram >= s1.logits_bytes) s1.slot_vram -= s1.logits_bytes;
        s1.logits = nullptr;
        s1.logits_bytes = 0;
    }
    void* lp = nullptr;
    if (!s1.alloc_dev(lp, need_bytes, err, "logits")) return false;
    s1.logits = static_cast<float*>(lp);
    s1.logits_bytes = need_bytes;
    return true;
}

bool MusaFastDflash2::ensure_slot1(std::string& err) {
    if (!impl_ || !impl_->loaded || !impl_->shared || impl_->device < 0) {
        err = "MusaFastDflash2: not loaded";
        return false;
    }
    if (slot1_impl_) return sync_slot1_from_shared_(err);
    Impl* created = new Impl();
    Impl& base = *impl_;
    created->cfg = base.cfg;
    created->device = base.device;
    created->shared = base.shared;
    created->owns_shared_vram = false;
    const int64_t head_rows = base.shared->bound_head ? base.shared->head_rows : int64_t{0};
    int prev_dev = 0;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (cudaSetDevice(base.device) != cudaSuccess) {
        (void)cudaGetLastError();
        err = "MusaFastDflash2: cudaSetDevice failed";
        delete created;
        return false;
    }
    struct FastDf2DevRestore {
        bool ok;
        int dev;
        ~FastDf2DevRestore() {
            if (ok) (void)cudaSetDevice(dev);
        }
    } restore{have_prev, prev_dev};
    if (!created->alloc_slot_buffers(head_rows, err)) {
        release_impl_resources_(*created);
        delete created;
        return false;
    }
    created->epoch = 0;
    created->loaded = true;
    created->bound_embed = base.shared->bound_embed;
    created->bound_head = base.shared->bound_head;
    slot1_impl_ = created;
    return true;
}

void MusaFastDflash2::release() noexcept {
    if (slot1_impl_) {
        release_impl_resources_(*slot1_impl_);
        delete slot1_impl_;
        slot1_impl_ = nullptr;
    }
    if (!impl_) return;
    Impl& im = *impl_;
    int prev_dev = 0;
    bool have_prev = false;
    if (im.device >= 0 && cudaGetDevice(&prev_dev) == cudaSuccess) {
        have_prev = true;
        (void)cudaSetDevice(im.device);
    }
    if (im.draft_inflight && im.ev_done) {
        if (cudaEventSynchronize(im.ev_done) != cudaSuccess) (void)cudaGetLastError();
        im.draft_inflight = false;
        im.inflight_ndraft = 0;
    }
    if (im.cs && cudaStreamSynchronize(im.cs) != cudaSuccess) (void)cudaGetLastError();
#if defined(CUDART_VERSION)
    for (int sk = 0; sk < 2; ++sk) {
        for (int k = 0; k < 7; ++k) {
            if (im.draft_exec[sk][k]) {
                (void)cudaGraphExecDestroy(im.draft_exec[sk][k]);
                im.draft_exec[sk][k] = nullptr;
            }
        }
    }
#endif
    for (size_t i = 0; i < im.owned_dev.size(); ++i) {
        if (im.owned_dev[i]) (void)cudaFree(im.owned_dev[i]);
    }
    im.owned_dev.clear();
    for (size_t i = 0; i < im.owned_host.size(); ++i) {
        if (im.owned_host[i]) (void)cudaFreeHost(im.owned_host[i]);
    }
    im.owned_host.clear();
    if (im.ev_wait) {
        (void)cudaEventDestroy(im.ev_wait);
        im.ev_wait = nullptr;
    }
    if (im.ev_done) {
        (void)cudaEventDestroy(im.ev_done);
        im.ev_done = nullptr;
    }
    if (im.cs) {
        (void)cudaStreamDestroy(im.cs);
        im.cs = nullptr;
    }
    im.shared.reset();
    (void)cudaGetLastError();
    if (have_prev) (void)cudaSetDevice(prev_dev);
    im = Impl();
}

bool MusaFastDflash2::load(const std::string& dir_path, int device, std::string& err) {
    if (!impl_) impl_ = new Impl();
    release();
    Impl& im = *impl_;
    im.device = device;

    int prev_dev = 0;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (cudaSetDevice(device) != cudaSuccess) {
        (void)cudaGetLastError();
        err = "MusaFastDflash2: cudaSetDevice failed";
        im.device = -1;
        return false;
    }
    struct FastDf2DevRestore {
        bool ok;
        int dev;
        ~FastDf2DevRestore() {
            if (ok) (void)cudaSetDevice(dev);
        }
    } restore{have_prev, prev_dev};

    auto sw = std::make_shared<Impl::SharedWeights>();
    sw->device = device;

    auto fail = [&](const std::string& msg) -> bool {
        err = msg;
        for (size_t i = 0; i < im.owned_host.size(); ++i) {
            if (im.owned_host[i]) (void)cudaFreeHost(im.owned_host[i]);
        }
        im.owned_host.clear();
        for (size_t i = 0; i < im.owned_dev.size(); ++i) {
            if (im.owned_dev[i]) (void)cudaFree(im.owned_dev[i]);
        }
        im.owned_dev.clear();
        if (im.ev_wait) {
            (void)cudaEventDestroy(im.ev_wait);
            im.ev_wait = nullptr;
        }
        if (im.ev_done) {
            (void)cudaEventDestroy(im.ev_done);
            im.ev_done = nullptr;
        }
        if (im.cs) {
            (void)cudaStreamDestroy(im.cs);
            im.cs = nullptr;
        }
        im.shared.reset();
        sw.reset();
        (void)cudaGetLastError();
        im = Impl();
        return false;
    };

    namespace fs = std::filesystem;
    std::string cfg_path;
    std::string st_path;
    {
        std::error_code ec;
        if (fs::is_directory(dir_path, ec)) {
            cfg_path = (fs::path(dir_path) / "config.json").string();
            st_path = (fs::path(dir_path) / "model.safetensors").string();
        } else {
            st_path = dir_path;
            cfg_path = (fs::path(dir_path).parent_path() / "config.json").string();
        }
    }

    std::string cfg_text;
    {
        std::ifstream cf(cfg_path, std::ios::binary);
        if (!cf) return fail("MusaFastDflash2: cannot open " + cfg_path);
        cfg_text.assign(std::istreambuf_iterator<char>(cf), std::istreambuf_iterator<char>());
    }
    FastDf2JsonVal root;
    std::string jerr;
    if (!FastDf2JsonParser(cfg_text).parse(root, jerr) || root.type != FastDf2JsonVal::kObj) {
        return fail("MusaFastDflash2: malformed " + cfg_path + " (" + jerr + ")");
    }

    MusaFastDflash2Config C;
    auto get_i = [&](const FastDf2JsonVal& obj, const char* key, int def) -> int {
        const FastDf2JsonVal* v = obj.get(key);
        return (v && v->type == FastDf2JsonVal::kNum) ? static_cast<int>(v->i64) : def;
    };
    auto get_i64 = [&](const FastDf2JsonVal& obj, const char* key, int64_t def) -> int64_t {
        const FastDf2JsonVal* v = obj.get(key);
        return (v && v->type == FastDf2JsonVal::kNum) ? v->i64 : def;
    };
    auto get_f = [&](const FastDf2JsonVal& obj, const char* key, float def) -> float {
        const FastDf2JsonVal* v = obj.get(key);
        return (v && v->type == FastDf2JsonVal::kNum) ? static_cast<float>(v->num) : def;
    };
    auto get_b = [&](const FastDf2JsonVal& obj, const char* key, bool def) -> bool {
        const FastDf2JsonVal* v = obj.get(key);
        return (v && v->type == FastDf2JsonVal::kBool) ? v->b : def;
    };

    C.hidden_size = get_i(root, "hidden_size", 0);
    C.num_layers = get_i(root, "num_hidden_layers", 0);
    C.num_heads = get_i(root, "num_attention_heads", 0);
    C.num_kv_heads = get_i(root, "num_key_value_heads", 0);
    C.head_dim = get_i(root, "head_dim", 128);
    C.intermediate_size = get_i(root, "intermediate_size", 0);
    C.vocab_size = get_i64(root, "draft_vocab_size", get_i64(root, "vocab_size", 0));
    C.block_size = get_i(root, "block_size", C.block_size);
    C.sliding_window = get_i(root, "sliding_window", C.sliding_window);
    C.use_sliding_window = get_b(root, "use_sliding_window", C.use_sliding_window);
    C.is_causal = get_b(root, "is_causal", C.is_causal);
    C.use_gemma_norm = get_b(root, "use_gemma_norm", C.use_gemma_norm);
    C.rms_norm_eps = get_f(root, "rms_norm_eps", C.rms_norm_eps);
    C.rope_theta = get_f(root, "rope_theta", C.rope_theta);
    if (const FastDf2JsonVal* rs = root.get("rope_scaling")) C.rope_theta = get_f(*rs, "rope_theta", C.rope_theta);
    if (const FastDf2JsonVal* rp = root.get("rope_parameters")) C.rope_theta = get_f(*rp, "rope_theta", C.rope_theta);
    const FastDf2JsonVal* dc = root.get("dflash_config");
    if (!dc || dc->type != FastDf2JsonVal::kObj) {
        return fail("MusaFastDflash2: config.json missing dflash_config object");
    }
    C.block_size = get_i(*dc, "block_size", C.block_size);
    C.mask_token_id = get_i(*dc, "mask_token_id", -1);
    C.conv_kernel_size = get_i(*dc, "conv_kernel_size", 2);
    C.conv_group_size = get_i(*dc, "conv_group_size", 16);
    C.selector_rank = get_i(*dc, "selector_rank", 256);
    C.selector_top_k = get_i(*dc, "selector_top_k", 16);
    C.output_multiplier = get_f(*dc, "output_multiplier", 1.0f);
    C.logit_softcap = get_f(*dc, "final_logit_softcapping", 0.0f);
    if (const FastDf2JsonVal* tl = dc->get("target_layer_ids"); tl && tl->type == FastDf2JsonVal::kArr) {
        for (size_t k = 0; k < tl->arr.size(); ++k) {
            if (tl->arr[k].type != FastDf2JsonVal::kNum) {
                return fail("MusaFastDflash2: non-numeric entry in target_layer_ids");
            }
            C.tap_layers.push_back(static_cast<int>(tl->arr[k].i64));
        }
    }

    if (C.tap_layers.empty()) return fail("MusaFastDflash2: target_layer_ids is empty");
    for (size_t a = 0; a < C.tap_layers.size(); ++a) {
        if (C.tap_layers[a] < 0 || C.tap_layers[a] >= 1024) {
            return fail("MusaFastDflash2: target_layer_ids entry out of range");
        }
        for (size_t b = 0; b < a; ++b) {
            if (C.tap_layers[b] == C.tap_layers[a]) return fail("MusaFastDflash2: duplicate target_layer_ids");
        }
    }

    const int N = C.hidden_size;
    const int I = C.intermediate_size;
    const int L = C.num_layers;
    const int HQ = C.num_heads * C.head_dim;
    const int KV = C.num_kv_heads * C.head_dim;
    const int TAP_N = static_cast<int>(C.tap_layers.size()) * N;
    const int DYN_R = 2 * C.conv_kernel_size * (N / C.conv_group_size);
    if (N <= 0 || (N % 512) != 0 || N > 3072 || I <= 0 || (I % 512) != 0 || L < 1 || L > 8 ||
        C.head_dim != 128 || C.num_kv_heads < 1 || C.num_kv_heads > 16 || C.num_heads < C.num_kv_heads ||
        (C.num_heads % C.num_kv_heads) != 0 || ((C.num_heads / C.num_kv_heads) % 4) != 0 ||
        C.block_size < 2 || C.block_size > kMaxRows || C.conv_kernel_size != 2 || C.conv_group_size <= 0 ||
        (N % C.conv_group_size) != 0 || ((2 * C.conv_kernel_size * (N / C.conv_group_size)) % 16) != 0 ||
        C.selector_rank != 256 || C.selector_top_k != kTopK ||
        (C.use_sliding_window && (C.sliding_window < C.block_size || C.sliding_window + 16 > kRing)) ||
        C.vocab_size <= 0 || C.mask_token_id < 0 || C.mask_token_id >= C.vocab_size) {
        return fail("MusaFastDflash2: unsupported drafter geometry in config.json");
    }
    auto u8_ok = [](int n_in, int n_out) -> bool { return imma_u8_bytes(n_in, n_out) > 0; };
    if (!u8_ok(TAP_N, N) || !u8_ok(N, C.selector_rank) || !u8_ok(N, DYN_R) || !u8_ok(N, HQ + 2 * KV) ||
        !u8_ok(N, 2 * KV) || !u8_ok(HQ, N) || !u8_ok(N, 2 * I) || !u8_ok(I, N)) {
        return fail("MusaFastDflash2: linear shape is not IMMA-U8 eligible");
    }
    sw->use_u4 = musa_fast_df2_u4_enabled();
    sw->use_u8_g32 = !sw->use_u4 && musa_fast_df2_g32_enabled();
    if (sw->use_u4) {
        auto u4_ok = [](int n_in, int n_out) -> bool { return imma_u4_bytes(n_in, n_out) > 0; };
        if (!u4_ok(TAP_N, N) || !u4_ok(N, DYN_R) || !u4_ok(N, HQ + 2 * KV) ||
            !u4_ok(HQ, N) || !u4_ok(N, 2 * I) || !u4_ok(I, N)) {
            return fail("MusaFastDflash2: linear shape is not IMMA-U4 eligible");
        }
    }

    FastDf2SafeTensors st;
    if (!st.open(st_path, err)) return fail(err);

    auto pack_u8_tensor = [&](const std::string& name, int n_in, int n_out, ImmaU8Meta& meta) -> bool {
        const FastDf2SafeTensorEntry* e = st.find(name);
        if (!e) {
            err = "MusaFastDflash2: missing tensor '" + name + "'";
            return false;
        }
        if (e->dtype != "BF16" && e->dtype != "F32") {
            err = "MusaFastDflash2: tensor '" + name + "' unsupported dtype " + e->dtype;
            return false;
        }
        if (e->elements() != static_cast<int64_t>(n_out) * static_cast<int64_t>(n_in)) {
            err = "MusaFastDflash2: tensor '" + name + "' element count mismatch";
            return false;
        }
        std::vector<uint8_t> raw;
        if (!st.read_into(*e, raw, err)) return false;
        std::vector<float> f32;
        if (!fast_df2_bytes_to_f32(raw, e->dtype, e->elements(), f32, err)) return false;
        raw.clear();
        raw.shrink_to_fit();
        const size_t bytes = sw->use_u8_g32 ? fast_df2_u8g32_bytes(n_in, n_out) : imma_u8_bytes(n_in, n_out);
        if (bytes == 0) {
            err = "MusaFastDflash2: ineligible U8 shape for " + name;
            return false;
        }
        std::vector<uint8_t> packed(bytes, 0);
        if (sw->use_u8_g32) {
            fast_df2_pack_u8g32_rows(f32.data(), packed.data(), n_in, n_out);
        } else {
            imma_pack_u8_rows(f32.data(), packed.data(), n_in, n_out, 0, n_out);
        }
        void* dev_ptr = nullptr;
        if (!sw->alloc_dev(dev_ptr, bytes, err, name.c_str())) return false;
        if (cudaMemcpy(dev_ptr, packed.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            (void)cudaGetLastError();
            err = "MusaFastDflash2: cudaMemcpy failed for " + name;
            return false;
        }
        meta = ImmaU8Meta{};
        meta.base = dev_ptr;
        meta.n_in = n_in;
        meta.n_out = n_out;
        meta.n_out_padded = sw->use_u8_g32 ? imma_pad64(n_out) : n_out;
        meta.scales_off = sw->use_u8_g32 ? fast_df2_u8g32_meta_off(n_in, n_out) : imma_u8_scales_off(n_in, n_out);
        meta.wsums_off = sw->use_u8_g32 ? 0u : imma_u8_wsums_off(n_in, n_out);
        meta.total_bytes = bytes;
        meta.orig_type = sw->use_u8_g32 ? kFastDf2U8G32Tag : 0u;
        return true;
    };

    auto pack_u8_concat = [&](const std::vector<std::pair<std::string, int>>& parts, int n_in,
                              const char* label, ImmaU8Meta& meta) -> bool {
        int n_out_tot = 0;
        for (const auto& pr : parts) n_out_tot += pr.second;
        std::vector<float> f32;
        f32.reserve(static_cast<size_t>(n_out_tot) * static_cast<size_t>(n_in));
        for (const auto& pr : parts) {
            const FastDf2SafeTensorEntry* e = st.find(pr.first);
            if (!e) {
                err = "MusaFastDflash2: missing tensor '" + pr.first + "'";
                return false;
            }
            if (e->dtype != "BF16" && e->dtype != "F32") {
                err = "MusaFastDflash2: tensor '" + pr.first + "' unsupported dtype " + e->dtype;
                return false;
            }
            if (e->elements() != static_cast<int64_t>(pr.second) * static_cast<int64_t>(n_in)) {
                err = "MusaFastDflash2: tensor '" + pr.first + "' element count mismatch";
                return false;
            }
            std::vector<uint8_t> raw;
            if (!st.read_into(*e, raw, err)) return false;
            std::vector<float> part_f32;
            if (!fast_df2_bytes_to_f32(raw, e->dtype, e->elements(), part_f32, err)) return false;
            f32.insert(f32.end(), part_f32.begin(), part_f32.end());
        }
        const size_t bytes =
            sw->use_u8_g32 ? fast_df2_u8g32_bytes(n_in, n_out_tot) : imma_u8_bytes(n_in, n_out_tot);
        if (bytes == 0) {
            err = std::string("MusaFastDflash2: ineligible fused U8 shape for ") + label;
            return false;
        }
        std::vector<uint8_t> packed(bytes, 0);
        if (sw->use_u8_g32) {
            fast_df2_pack_u8g32_rows(f32.data(), packed.data(), n_in, n_out_tot);
        } else {
            imma_pack_u8_rows(f32.data(), packed.data(), n_in, n_out_tot, 0, n_out_tot);
        }
        void* dev_ptr = nullptr;
        if (!sw->alloc_dev(dev_ptr, bytes, err, label)) return false;
        if (cudaMemcpy(dev_ptr, packed.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            (void)cudaGetLastError();
            err = std::string("MusaFastDflash2: cudaMemcpy failed for ") + label;
            return false;
        }
        meta = ImmaU8Meta{};
        meta.base = dev_ptr;
        meta.n_in = n_in;
        meta.n_out = n_out_tot;
        meta.n_out_padded = sw->use_u8_g32 ? imma_pad64(n_out_tot) : n_out_tot;
        meta.scales_off =
            sw->use_u8_g32 ? fast_df2_u8g32_meta_off(n_in, n_out_tot) : imma_u8_scales_off(n_in, n_out_tot);
        meta.wsums_off = sw->use_u8_g32 ? 0u : imma_u8_wsums_off(n_in, n_out_tot);
        meta.total_bytes = bytes;
        meta.orig_type = sw->use_u8_g32 ? kFastDf2U8G32Tag : 0u;
        return true;
    };

    auto pack_u4_tensor = [&](const std::string& name, int n_in, int n_out, ImmaU4DenseMeta& meta) -> bool {
        const FastDf2SafeTensorEntry* e = st.find(name);
        if (!e) {
            err = "MusaFastDflash2: missing tensor '" + name + "'";
            return false;
        }
        if (e->dtype != "BF16" && e->dtype != "F32") {
            err = "MusaFastDflash2: tensor '" + name + "' unsupported dtype " + e->dtype;
            return false;
        }
        if (e->elements() != static_cast<int64_t>(n_out) * static_cast<int64_t>(n_in)) {
            err = "MusaFastDflash2: tensor '" + name + "' element count mismatch";
            return false;
        }
        std::vector<uint8_t> raw;
        if (!st.read_into(*e, raw, err)) return false;
        std::vector<float> f32;
        if (!fast_df2_bytes_to_f32(raw, e->dtype, e->elements(), f32, err)) return false;
        raw.clear();
        raw.shrink_to_fit();
        const size_t bytes = imma_u4_bytes(n_in, n_out);
        if (bytes == 0) {
            err = "MusaFastDflash2: ineligible U4 shape for " + name;
            return false;
        }
        std::vector<uint8_t> packed(bytes, 0);
        imma_pack_u4_rows(f32.data(), packed.data(), n_in, n_out, 0, n_out);
        void* dev_ptr = nullptr;
        if (!sw->alloc_dev(dev_ptr, bytes, err, name.c_str())) return false;
        if (cudaMemcpy(dev_ptr, packed.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            (void)cudaGetLastError();
            err = "MusaFastDflash2: cudaMemcpy failed for " + name;
            return false;
        }
        meta = ImmaU4DenseMeta{};
        meta.base = dev_ptr;
        meta.n_in = n_in;
        meta.n_out = n_out;
        meta.scales_off = imma_u4_scales_off(n_in, n_out);
        meta.wsums_off = imma_u4_wsums_off(n_in, n_out);
        meta.total_bytes = bytes;
        meta.orig_type = 0;
        meta.n_out_padded = n_out;
        meta.is_u3 = false;
        meta.smooth_off = 0;
        meta.asym_group = 0;
        meta.u8_tail_rows = 0;
        meta.tail_off = 0;
        meta.tail_scales_off = 0;
        return true;
    };

    auto pack_u4_concat = [&](const std::vector<std::pair<std::string, int>>& parts, int n_in,
                              const char* label, ImmaU4DenseMeta& meta) -> bool {
        int n_out_tot = 0;
        for (const auto& pr : parts) n_out_tot += pr.second;
        std::vector<float> f32;
        f32.reserve(static_cast<size_t>(n_out_tot) * static_cast<size_t>(n_in));
        for (const auto& pr : parts) {
            const FastDf2SafeTensorEntry* e = st.find(pr.first);
            if (!e) {
                err = "MusaFastDflash2: missing tensor '" + pr.first + "'";
                return false;
            }
            if (e->dtype != "BF16" && e->dtype != "F32") {
                err = "MusaFastDflash2: tensor '" + pr.first + "' unsupported dtype " + e->dtype;
                return false;
            }
            if (e->elements() != static_cast<int64_t>(pr.second) * static_cast<int64_t>(n_in)) {
                err = "MusaFastDflash2: tensor '" + pr.first + "' element count mismatch";
                return false;
            }
            std::vector<uint8_t> raw;
            if (!st.read_into(*e, raw, err)) return false;
            std::vector<float> part_f32;
            if (!fast_df2_bytes_to_f32(raw, e->dtype, e->elements(), part_f32, err)) return false;
            f32.insert(f32.end(), part_f32.begin(), part_f32.end());
        }
        const size_t bytes = imma_u4_bytes(n_in, n_out_tot);
        if (bytes == 0) {
            err = std::string("MusaFastDflash2: ineligible fused U4 shape for ") + label;
            return false;
        }
        std::vector<uint8_t> packed(bytes, 0);
        imma_pack_u4_rows(f32.data(), packed.data(), n_in, n_out_tot, 0, n_out_tot);
        void* dev_ptr = nullptr;
        if (!sw->alloc_dev(dev_ptr, bytes, err, label)) return false;
        if (cudaMemcpy(dev_ptr, packed.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            (void)cudaGetLastError();
            err = std::string("MusaFastDflash2: cudaMemcpy failed for ") + label;
            return false;
        }
        meta = ImmaU4DenseMeta{};
        meta.base = dev_ptr;
        meta.n_in = n_in;
        meta.n_out = n_out_tot;
        meta.scales_off = imma_u4_scales_off(n_in, n_out_tot);
        meta.wsums_off = imma_u4_wsums_off(n_in, n_out_tot);
        meta.total_bytes = bytes;
        meta.orig_type = 0;
        meta.n_out_padded = n_out_tot;
        meta.is_u3 = false;
        meta.smooth_off = 0;
        meta.asym_group = 0;
        meta.u8_tail_rows = 0;
        meta.tail_off = 0;
        meta.tail_scales_off = 0;
        return true;
    };

    auto read_f32_tensor = [&](const std::string& name, int64_t rows, int64_t cols, bool add1,
                               const float*& out_ptr) -> bool {
        const FastDf2SafeTensorEntry* e = st.find(name);
        if (!e) {
            err = "MusaFastDflash2: missing tensor '" + name + "'";
            return false;
        }
        if (e->dtype != "BF16" && e->dtype != "F32") {
            err = "MusaFastDflash2: tensor '" + name + "' unsupported dtype " + e->dtype;
            return false;
        }
        if (e->elements() != rows * cols) {
            err = "MusaFastDflash2: tensor '" + name + "' element count mismatch";
            return false;
        }
        std::vector<uint8_t> raw;
        if (!st.read_into(*e, raw, err)) return false;
        std::vector<float> f32;
        if (!fast_df2_bytes_to_f32(raw, e->dtype, e->elements(), f32, err)) return false;
        if (add1) {
            for (size_t k = 0; k < f32.size(); ++k) f32[k] += 1.0f;
        }
        float* dev_ptr = nullptr;
        if (!sw->alloc_typed<float>(dev_ptr, f32.size(), err, name.c_str())) {
            return false;
        }
        if (cudaMemcpy(dev_ptr, f32.data(), f32.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            (void)cudaGetLastError();
            err = "MusaFastDflash2: cudaMemcpy failed for " + name;
            return false;
        }
        out_ptr = dev_ptr;
        return true;
    };

    auto read_codebook = [&](const std::string& name, int64_t rows, int64_t cols, const uint16_t*& out_ptr) -> bool {
        const FastDf2SafeTensorEntry* e = st.find(name);
        if (!e) {
            err = "MusaFastDflash2: missing tensor '" + name + "'";
            return false;
        }
        if (e->dtype != "BF16") {
            err = "MusaFastDflash2: codebook '" + name + "' must be BF16";
            return false;
        }
        if (e->elements() != rows * cols) {
            err = "MusaFastDflash2: codebook '" + name + "' element count mismatch";
            return false;
        }
        std::vector<uint8_t> raw;
        if (!st.read_into(*e, raw, err)) return false;
        void* dev_ptr = nullptr;
        if (!sw->alloc_dev(dev_ptr, raw.size(), err, name.c_str())) return false;
        if (cudaMemcpy(dev_ptr, raw.data(), raw.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            (void)cudaGetLastError();
            err = "MusaFastDflash2: cudaMemcpy failed for " + name;
            return false;
        }
        out_ptr = static_cast<const uint16_t*>(dev_ptr);
        return true;
    };

    const bool gn = C.use_gemma_norm;
    if (sw->use_u4) {
        if (!pack_u4_tensor("fc.weight", TAP_N, N, sw->fc_w_u4)) return fail(err);
    } else if (!pack_u8_tensor("fc.weight", TAP_N, N, sw->fc_w)) {
        return fail(err);
    }
    if (!read_f32_tensor("hidden_norm.weight", 1, N, gn, sw->hidden_norm)) return fail(err);
    if (!read_f32_tensor("norm.weight", 1, N, gn, sw->final_norm)) return fail(err);
    if (!pack_u8_tensor("candidate_selector.hidden_projection.weight", N, C.selector_rank, sw->sel_proj_w)) {
        return fail(err);
    }
    if (!read_codebook("candidate_selector.predecessor_codebook", C.vocab_size, C.selector_rank, sw->pred_cb)) {
        return fail(err);
    }
    if (!read_codebook("candidate_selector.successor_codebook", C.vocab_size, C.selector_rank, sw->succ_cb)) {
        return fail(err);
    }

    sw->layers.resize(static_cast<size_t>(L));
    for (int l = 0; l < L; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        auto& W = sw->layers[static_cast<size_t>(l)];
        if (!read_f32_tensor(p + "input_layernorm.weight", 1, N, gn, W.input_norm)) return fail(err);
        if (!read_f32_tensor(p + "post_attention_layernorm.weight", 1, N, gn, W.post_attn_norm)) return fail(err);
        if (!read_f32_tensor(p + "self_attn.q_norm.weight", 1, C.head_dim, gn, W.q_norm)) return fail(err);
        if (!read_f32_tensor(p + "self_attn.k_norm.weight", 1, C.head_dim, gn, W.k_norm)) return fail(err);
        if (!read_f32_tensor(p + "attention_conv.base_kernel", 4, N, false, W.attn_conv_base)) return fail(err);
        if (!read_f32_tensor(p + "mlp_conv.base_kernel", 4, N, false, W.mlp_conv_base)) return fail(err);
        if (sw->use_u4) {
            if (!pack_u4_tensor(p + "attention_conv.kernel_projection.weight", N, DYN_R, W.attn_conv_proj_u4)) {
                return fail(err);
            }
            if (!pack_u4_tensor(p + "mlp_conv.kernel_projection.weight", N, DYN_R, W.mlp_conv_proj_u4)) {
                return fail(err);
            }
            if (!pack_u4_concat({{p + "self_attn.q_proj.weight", HQ},
                                 {p + "self_attn.k_proj.weight", KV},
                                 {p + "self_attn.v_proj.weight", KV}},
                                N, "qkv_proj", W.qkv_proj_u4)) {
                return fail(err);
            }
        } else {
            if (!pack_u8_tensor(p + "attention_conv.kernel_projection.weight", N, DYN_R, W.attn_conv_proj)) {
                return fail(err);
            }
            if (!pack_u8_tensor(p + "mlp_conv.kernel_projection.weight", N, DYN_R, W.mlp_conv_proj)) {
                return fail(err);
            }
            if (!pack_u8_concat({{p + "self_attn.q_proj.weight", HQ},
                                 {p + "self_attn.k_proj.weight", KV},
                                 {p + "self_attn.v_proj.weight", KV}},
                                N, "qkv_proj", W.qkv_proj)) {
                return fail(err);
            }
        }
        if (!pack_u8_concat({{p + "self_attn.k_proj.weight", KV},
                             {p + "self_attn.v_proj.weight", KV}},
                            N, "kv_proj", W.kv_proj)) {
            return fail(err);
        }
        if (sw->use_u4) {
            if (!pack_u4_tensor(p + "self_attn.o_proj.weight", HQ, N, W.o_proj_u4)) return fail(err);
            if (!pack_u4_concat({{p + "mlp.gate_proj.weight", I},
                                 {p + "mlp.up_proj.weight", I}},
                                N, "gu_proj", W.gu_proj_u4)) {
                return fail(err);
            }
            if (!pack_u4_tensor(p + "mlp.down_proj.weight", I, N, W.down_proj_u4)) return fail(err);
        } else {
            if (!pack_u8_tensor(p + "self_attn.o_proj.weight", HQ, N, W.o_proj)) return fail(err);
            if (!pack_u8_concat({{p + "mlp.gate_proj.weight", I},
                                 {p + "mlp.up_proj.weight", I}},
                                N, "gu_proj", W.gu_proj)) {
                return fail(err);
            }
            if (!pack_u8_tensor(p + "mlp.down_proj.weight", I, N, W.down_proj)) return fail(err);
        }
    }

    if (!sw->alloc_typed<double>(sw->d_rope_inv, 64u, err, "d_rope_inv")) {
        return fail(err);
    }
    {
        std::vector<double> inv(64);
        for (int i = 0; i < 64; ++i) {
            inv[static_cast<size_t>(i)] =
                std::pow(static_cast<double>(C.rope_theta), -static_cast<double>(2 * i) / 128.0);
        }
        if (cudaMemcpy(sw->d_rope_inv, inv.data(), inv.size() * sizeof(double), cudaMemcpyHostToDevice) !=
            cudaSuccess) {
            (void)cudaGetLastError();
            return fail("MusaFastDflash2: failed copying rope_inv");
        }
    }

    im.cfg = C;
    im.shared = std::move(sw);
    im.owns_shared_vram = true;
    if (!im.alloc_slot_buffers(0, err)) return fail(err);
    im.epoch = 0;
    im.loaded = true;
    return true;
}

bool MusaFastDflash2::clone_shared_weights_from(const MusaFastDflash2& master, std::string& err) {
    if (&master == this) {
        err = "MusaFastDflash2: cannot clone_shared_weights_from self";
        return false;
    }
    if (!master.impl_ || !master.impl_->loaded || !master.impl_->shared) {
        err = "MusaFastDflash2: master must be loaded before clone_shared_weights_from()";
        return false;
    }
    const Impl& mim = *master.impl_;
    if (!mim.bound_embed || !mim.shared->bound_embed || !mim.shared->host_embed_fn || !mim.shared->d_mask_emb) {
        err = "MusaFastDflash2: master must bind_host_embed() before clone_shared_weights_from()";
        return false;
    }
    if (!mim.bound_head || !mim.shared->bound_head || mim.shared->head_rows <= 0) {
        err = "MusaFastDflash2: master must bind_head() before clone_shared_weights_from()";
        return false;
    }

    std::shared_ptr<Impl::SharedWeights> sw = mim.shared;
    const MusaFastDflash2Config cfg_copy = mim.cfg;
    const int dev = mim.device;

    if (!impl_) impl_ = new Impl();
    release();
    Impl& im = *impl_;
    im.device = dev;

    int prev_dev = 0;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (cudaSetDevice(dev) != cudaSuccess) {
        (void)cudaGetLastError();
        err = "MusaFastDflash2: cudaSetDevice failed";
        im.device = -1;
        return false;
    }
    struct FastDf2DevRestore {
        bool ok;
        int dev;
        ~FastDf2DevRestore() {
            if (ok) (void)cudaSetDevice(dev);
        }
    } restore{have_prev, prev_dev};

    im.cfg = cfg_copy;
    im.shared = std::move(sw);
    im.owns_shared_vram = false;
    if (!im.alloc_slot_buffers(im.shared->head_rows, err)) {
        release();
        return false;
    }
    im.epoch = 0;
    im.loaded = true;
    im.bound_embed = true;
    im.bound_head = true;
    return true;
}

bool MusaFastDflash2::bind_host_embed(std::function<void(int32_t, float*)> fn, std::string& err) {
    if (!impl_ || !impl_->loaded || !impl_->shared) {
        err = "MusaFastDflash2: load() must succeed before bind_host_embed()";
        return false;
    }
    if (!fn) {
        err = "MusaFastDflash2: empty host embed callback";
        return false;
    }
    Impl& im = *impl_;
    if (im.draft_inflight) {
        err = "MusaFastDflash2: cannot bind_host_embed() while draft_launch() is inflight";
        return false;
    }
    int prev_dev = 0;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (cudaSetDevice(im.device) != cudaSuccess) {
        (void)cudaGetLastError();
        err = "MusaFastDflash2: cudaSetDevice failed";
        return false;
    }
    struct FastDf2DevRestore {
        bool ok;
        int dev;
        ~FastDf2DevRestore() {
            if (ok) (void)cudaSetDevice(dev);
        }
    } restore{have_prev, prev_dev};

    const int N = im.cfg.hidden_size;
    if (!im.h_anchor_emb) {
        if (!im.alloc_host_typed<float>(im.h_anchor_emb, static_cast<size_t>(N), err, "h_anchor_emb")) {
            return false;
        }
    }
    std::vector<float> mask_row(static_cast<size_t>(N));
    try {
        fn(im.cfg.mask_token_id, mask_row.data());
    } catch (const std::exception& e) {
        err = std::string("MusaFastDflash2: mask embed callback failed: ") + e.what();
        return false;
    } catch (...) {
        err = "MusaFastDflash2: mask embed callback failed";
        return false;
    }
    if (!im.shared->d_mask_emb) {
        if (!im.shared->alloc_typed<float>(im.shared->d_mask_emb, static_cast<size_t>(N), err, "d_mask_emb")) {
            return false;
        }
    }
    if (!im.d_anchor_emb) {
        if (!im.alloc_typed<float>(im.d_anchor_emb, static_cast<size_t>(N), err, "d_anchor_emb")) {
            return false;
        }
    }
    if (cudaMemcpy(im.shared->d_mask_emb, mask_row.data(), static_cast<size_t>(N) * sizeof(float),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        (void)cudaGetLastError();
        err = "MusaFastDflash2: failed uploading mask embedding";
        return false;
    }
    im.shared->host_embed_fn = std::move(fn);
    im.shared->bound_embed = true;
    im.bound_embed = true;
    return true;
}

bool MusaFastDflash2::bind_head(const void* head_w_dev, uint32_t head_type, int64_t head_rows, float head_scale,
                                std::string& err) {
    if (!impl_ || !impl_->loaded || !impl_->shared) {
        err = "MusaFastDflash2: load() must succeed before bind_head()";
        return false;
    }
    if (!head_w_dev || head_rows <= 0) {
        err = "MusaFastDflash2: invalid head_w_dev or head_rows";
        return false;
    }
    Impl& im = *impl_;
    if (im.draft_inflight) {
        err = "MusaFastDflash2: cannot bind_head() while draft_launch() is inflight";
        return false;
    }
    if (im.shared.use_count() > 1 && head_rows > im.shared->head_rows) {
        err = "MusaFastDflash2: cannot rebind larger head_rows while shared weights are cloned";
        return false;
    }
    int prev_dev = 0;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (cudaSetDevice(im.device) != cudaSuccess) {
        (void)cudaGetLastError();
        err = "MusaFastDflash2: cudaSetDevice failed";
        return false;
    }
    struct FastDf2DevRestore {
        bool ok;
        int dev;
        ~FastDf2DevRestore() {
            if (ok) (void)cudaSetDevice(dev);
        }
    } restore{have_prev, prev_dev};

    Impl::SharedWeights& sw = *im.shared;
    const ImmaU4DenseMeta* u4 = imma_lookup_u4_dense(head_w_dev);
    if (u4 && u4->is_u3) {
        const int full_padded_rows = u4->n_out_padded > 0 ? u4->n_out_padded : u4->n_out;
        const bool full_head = head_rows == u4->n_out &&
                               u4->scales_off == imma_u3_meta_off(2048, full_padded_rows);
        const bool prefix_head = head_rows > 0 && (head_rows % 64) == 0 &&
                                 head_rows < u4->n_out && full_padded_rows == u4->n_out &&
                                 u4->scales_off == imma_u3_meta_off(2048, u4->n_out);
        if (u4->n_in != im.cfg.hidden_size || u4->asym_group != 0 || (!full_head && !prefix_head)) {
            err = "MusaFastDflash2: U3 head shape mismatch";
            return false;
        }
        sw.head_is_u3 = true;
        sw.head_u4 = *u4;
        if (prefix_head) {
            sw.head_u4.n_out = static_cast<int>(head_rows);
            if (sw.head_u4.n_out != static_cast<int>(head_rows)) {
                err = "MusaFastDflash2: U3 prefix head_rows out of range";
                return false;
            }
            sw.head_u4.n_out_padded = sw.head_u4.n_out;
        }
    } else {
        if (head_type != 0u && head_type != 30u && !strata::kernels::native_mmvq_supported(static_cast<int>(head_type))) {
            err = "MusaFastDflash2: unsupported head GGUF type " + std::to_string(head_type);
            return false;
        }
        sw.head_is_u3 = false;
        sw.head_w = head_w_dev;
        sw.head_type = head_type;
    }
    sw.head_rows = head_rows;
    sw.head_scale = head_scale;

    // Free previous logits buffer if any (tracked in owned_dev).
    if (im.logits) {
        for (size_t i = 0; i < im.owned_dev.size(); ++i) {
            if (im.owned_dev[i] == im.logits) {
                (void)cudaFree(im.logits);
                im.owned_dev[i] = nullptr;
                break;
            }
        }
        if (im.slot_vram >= im.logits_bytes) im.slot_vram -= im.logits_bytes;
        im.logits = nullptr;
        im.logits_bytes = 0;
    }
    const size_t lb = static_cast<size_t>(kMaxDrafts) * static_cast<size_t>(head_rows) * sizeof(float);
    void* lp = nullptr;
    if (!im.alloc_dev(lp, lb, err, "logits")) return false;
    im.logits = static_cast<float*>(lp);
    im.logits_bytes = lb;
    sw.bound_head = true;
    im.bound_head = true;
    return true;
}

bool MusaFastDflash2::context(const float* taps_dev, int64_t n, int64_t pos0, void* stream, std::string& err) {
    if (!impl_ || !impl_->loaded || !impl_->shared) {
        err = "MusaFastDflash2: not loaded";
        return false;
    }
    Impl& im = *impl_;
    if (im.draft_inflight) {
        err = "MusaFastDflash2: cannot call context() while draft_launch() is inflight";
        return false;
    }
    if (n <= 0) return true;
    if (!taps_dev) {
        err = "MusaFastDflash2: taps_dev is null";
        return false;
    }
    if (pos0 < 0) {
        err = "MusaFastDflash2: negative pos0";
        return false;
    }
    if (!im.cfg.use_sliding_window && pos0 + n > kRing) {
        err = "MusaFastDflash2: context exceeds ring capacity";
        return false;
    }
    int prev_dev = 0;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (cudaSetDevice(im.device) != cudaSuccess) {
        (void)cudaGetLastError();
        err = "MusaFastDflash2: cudaSetDevice failed";
        return false;
    }
    struct FastDf2DevRestore {
        bool ok;
        int dev;
        ~FastDf2DevRestore() {
            if (ok) (void)cudaSetDevice(dev);
        }
    } restore{have_prev, prev_dev};
    cudaStream_t st = stream ? static_cast<cudaStream_t>(stream) : im.cs;
    if (!im.ingest_context(taps_dev, n, pos0, st, err)) return false;
    const cudaError_t se = cudaStreamSynchronize(st);
    if (se != cudaSuccess) {
        (void)cudaGetLastError();
        err = std::string("MusaFastDflash2: context sync: ") + cudaGetErrorString(se);
        return false;
    }
    return true;
}

bool MusaFastDflash2::draft(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int ndraft,
                            int32_t* drafts, float* probs, void* stream, std::string& err) {
    if (!impl_ || !impl_->loaded || !impl_->shared) {
        err = "MusaFastDflash2: not loaded";
        return false;
    }
    Impl& im = *impl_;
    const Impl::SharedWeights& sw = *im.shared;
    if (!im.bound_embed || !im.bound_head || !sw.bound_embed || !sw.bound_head) {
        err = "MusaFastDflash2: bind_host_embed() and bind_head() required before draft()";
        return false;
    }
    if (!im.async_enqueue_only && im.draft_inflight) {
        err = "MusaFastDflash2: cannot call draft() while draft_launch() is inflight";
        return false;
    }
    if (n_new < 0 || n_new > kMaxRows) {
        err = "MusaFastDflash2: n_new must be in 0..8";
        return false;
    }
    if (n_new > 0 && !taps_dev) {
        err = "MusaFastDflash2: taps_dev is null with n_new > 0";
        return false;
    }
    if (pos0 < 0) {
        err = "MusaFastDflash2: negative pos0";
        return false;
    }
    const int64_t s_pos = pos0 + static_cast<int64_t>(n_new);
    if (!im.cfg.use_sliding_window && s_pos > kRing) {
        err = "MusaFastDflash2: context exceeds ring capacity";
        return false;
    }
    const int max_nd = std::min(im.cfg.block_size - 1, kMaxDrafts);
    if (ndraft < 1 || ndraft > max_nd) {
        err = "MusaFastDflash2: invalid ndraft";
        return false;
    }
    if (anchor < 0) {
        err = "MusaFastDflash2: negative anchor token";
        return false;
    }

    int prev_dev = 0;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (cudaSetDevice(im.device) != cudaSuccess) {
        (void)cudaGetLastError();
        err = "MusaFastDflash2: cudaSetDevice failed";
        return false;
    }
    struct FastDf2DevRestore {
        bool ok;
        int dev;
        ~FastDf2DevRestore() {
            if (ok) (void)cudaSetDevice(dev);
        }
    } restore{have_prev, prev_dev};

    cudaStream_t st = stream ? static_cast<cudaStream_t>(stream) : im.cs;

    struct FastDf2ProfGuard {
        bool on = false;
        cudaEvent_t ev[7] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
        bool rec[7] = {false, false, false, false, false, false, false};
        void init(bool enable) {
            if (!enable) return;
            bool ok = true;
            for (int i = 0; i < 7; ++i) {
                if (cudaEventCreate(&ev[i]) != cudaSuccess) {
                    (void)cudaGetLastError();
                    ev[i] = nullptr;
                    ok = false;
                }
            }
            on = ok;
        }
        void mark(int idx, cudaStream_t s) {
            if (on && ev[idx] != nullptr) {
                rec[idx] = (cudaEventRecord(ev[idx], s) == cudaSuccess);
            }
        }
        void finish(bool use_u4, int n_new_arg, int nd, cudaStream_t s) {
            (void)s;
            if (!on) return;
            float total = 0.0f;
            float seg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float part_ms = 0.0f, merge_ms = 0.0f, sel_ms = 0.0f;
            if (rec[0] && rec[4]) (void)cudaEventElapsedTime(&total, ev[0], ev[4]);
            for (int i = 0; i < 4; ++i) {
                if (rec[i] && rec[i + 1]) (void)cudaEventElapsedTime(&seg[i], ev[i], ev[i + 1]);
            }
            if (rec[3] && rec[5]) (void)cudaEventElapsedTime(&part_ms, ev[3], ev[5]);
            if (rec[5] && rec[6]) (void)cudaEventElapsedTime(&merge_ms, ev[5], ev[6]);
            if (rec[6] && rec[4]) (void)cudaEventElapsedTime(&sel_ms, ev[6], ev[4]);
            std::fprintf(stderr,
                         "[herd-fast-df2-prof] use_u4=%d n_new=%d nd=%d total=%.3fms "
                         "(ingest=%.3f layers=%.3f head=%.3f topk_sel=%.3f) "
                         "[part=%.3f merge=%.3f sel=%.3f]\n",
                         use_u4 ? 1 : 0, n_new_arg, nd, total, seg[0], seg[1], seg[2], seg[3],
                         part_ms, merge_ms, sel_ms);
            for (int i = 0; i < 7; ++i) {
                if (ev[i]) {
                    (void)cudaEventDestroy(ev[i]);
                    ev[i] = nullptr;
                }
            }
            on = false;
        }
        ~FastDf2ProfGuard() {
            for (int i = 0; i < 7; ++i) {
                if (ev[i]) (void)cudaEventDestroy(ev[i]);
            }
        }
    } profg;
    profg.init(!im.async_enqueue_only && musa_fast_df2_prof_enabled());
    profg.mark(0, st);

    if (n_new > 0) {
        if (!im.ingest_context(taps_dev, static_cast<int64_t>(n_new), pos0, st, err)) return false;
    }

    const int B = im.cfg.block_size;
    const int N = im.cfg.hidden_size;
    const int I = im.cfg.intermediate_size;
    const int G = im.cfg.conv_group_size;
    const int HQ = im.cfg.num_heads * im.cfg.head_dim;
    const int L = im.cfg.num_layers;
    const int dyn_stride = 2 * im.cfg.conv_kernel_size * (N / G);
    const float eps = im.cfg.rms_norm_eps;
    const int win = im.cfg.use_sliding_window ? im.cfg.sliding_window : 0;
    const int causal = im.cfg.is_causal ? 1 : 0;
    const int32_t epoch_i = static_cast<int32_t>(im.epoch);

    try {
        sw.host_embed_fn(anchor, im.h_anchor_emb);
    } catch (const std::exception& e) {
        err = std::string("MusaFastDflash2: anchor embed callback failed: ") + e.what();
        return false;
    } catch (...) {
        err = "MusaFastDflash2: anchor embed callback failed";
        return false;
    }
    if (cudaMemcpyAsync(im.d_anchor_emb, im.h_anchor_emb, static_cast<size_t>(N) * sizeof(float),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        err = "MusaFastDflash2: anchor embed upload failed";
        return false;
    }
    fast_df2_fill_embed_kernel<<<(N + 255) / 256, 256, 0, st>>>(im.d_anchor_emb, sw.d_mask_emb, im.h, N, B);

    ImmaCompactX cx{};
    uint32_t* g32_u32 = nullptr;
    FastDf2G32Meta* g32_meta = nullptr;
    int g32_n_in = 0;
    int g32_rows = 0;
    auto carve_cx = [&](int n_in, int rows, uint32_t*& x_u32_out, float*& x_scales_out,
                        uint32_t*& x_sums_out) -> bool {
        const size_t need = imma_compact_x_bytes(n_in, rows);
        if (!im.scratch || need == 0 || need > im.scratch_bytes) {
            err = "MusaFastDflash2: scratch buffer too small for fused ImmaCompactX";
            return false;
        }
        const size_t codes_b = imma_align16(static_cast<size_t>(rows) * static_cast<size_t>(n_in));
        const size_t scales_b = imma_align16(static_cast<size_t>(rows) * sizeof(float));
        auto* base = static_cast<uint8_t*>(im.scratch);
        x_u32_out = reinterpret_cast<uint32_t*>(base);
        x_scales_out = reinterpret_cast<float*>(base + codes_b);
        x_sums_out = reinterpret_cast<uint32_t*>(base + codes_b + scales_b);
        cx.x_u32 = x_u32_out;
        cx.x_scales = x_scales_out;
        cx.x_sums = x_sums_out;
        cx.n_in = n_in;
        cx.rows = rows;
        return true;
    };
    auto carve_g32 = [&](int n_in, int rows) -> bool {
        const size_t need = fast_df2_u8g32_x_bytes(n_in, rows);
        if (!im.scratch || need == 0 || need > im.scratch_bytes) {
            err = "MusaFastDflash2: scratch buffer too small for U8_G32";
            return false;
        }
        const size_t codes_b = imma_align16(static_cast<size_t>(rows) * static_cast<size_t>(n_in));
        auto* base = static_cast<uint8_t*>(im.scratch);
        g32_u32 = reinterpret_cast<uint32_t*>(base);
        g32_meta = reinterpret_cast<FastDf2G32Meta*>(base + codes_b);
        g32_n_in = n_in;
        g32_rows = rows;
        return true;
    };
    auto quant = [&](const float* x, int n_in, int rows) -> bool {
        if (sw.use_u8_g32) {
            if (!fast_df2_quant_u8g32(x, n_in, rows, im.scratch, im.scratch_bytes, st, g32_u32, g32_meta)) {
                err = "MusaFastDflash2: fast_df2_quant_u8g32 failed";
                return false;
            }
            g32_n_in = n_in;
            g32_rows = rows;
        return true;
        }
        if (!imma_quant_compact_u8(x, nullptr, n_in, rows, im.scratch, im.scratch_bytes, st, &cx)) {
            err = "MusaFastDflash2: imma_quant_compact_u8 failed";
            return false;
        }
        return true;
    };
    auto linear = [&](const ImmaU8Meta& w8, const ImmaU4DenseMeta& w4, float* y) -> bool {
        if (sw.use_u4) {
            if (!imma_u4_dense_decode_prequant(w4, cx, y, st, 1.0f)) {
                err = "MusaFastDflash2: imma_u4_dense_decode_prequant failed";
                return false;
            }
        } else if (sw.use_u8_g32) {
            if (!fast_df2_u8g32_decode_prequant(w8, g32_u32, g32_meta, g32_n_in, g32_rows, y, st, 1.0f)) {
                err = "MusaFastDflash2: fast_df2_u8g32_decode_prequant failed";
                return false;
            }
        } else if (!imma_u8_decode_prequant(w8, cx, y, st, 1.0f)) {
            err = "MusaFastDflash2: imma_u8_decode_prequant failed";
            return false;
        }
        return true;
    };
    auto linear_u8 = [&](const ImmaU8Meta& w, float* y) -> bool {
        if (sw.use_u8_g32) {
            if (!fast_df2_u8g32_decode_prequant(w, g32_u32, g32_meta, g32_n_in, g32_rows, y, st, 1.0f)) {
                err = "MusaFastDflash2: fast_df2_u8g32_decode_prequant failed";
                return false;
            }
        return true;
        }
        if (!imma_u8_decode_prequant(w, cx, y, st, 1.0f)) {
            err = "MusaFastDflash2: imma_u8_decode_prequant failed";
            return false;
        }
        return true;
    };
    auto chk_launch = [&](const char* op) -> bool {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("MusaFastDflash2: ") + op + ": " + cudaGetErrorString(e);
            return false;
        }
        return true;
    };

    const bool fuse_q = musa_fast_df2_fuse_quant_enabled() && (N == 2048) && (I == 6144) && (G == 16);
    uint32_t* cx_u32 = nullptr;
    float* cx_sc = nullptr;
    uint32_t* cx_su = nullptr;

    const int q_groups = (im.cfg.num_heads / im.cfg.num_kv_heads) / 4;
    const int64_t eff_ctx = (win > 0 && s_pos > (int64_t)win) ? (int64_t)win : s_pos;
    const bool use_splitk = (eff_ctx >= 128);
    const int nd = ndraft;
    const int eff_rows = std::min(nd + 1, B);
    profg.mark(1, st);
    auto run_draft_body = [&](bool use_dev_args) -> bool {
        if (use_dev_args) {
#if defined(CUDART_VERSION)
            fast_df2_rope_table_d_kernel<<<eff_rows, 64, 0, st>>>(im.d_draft_args, eff_rows, sw.d_rope_inv, im.rt_blk);
#else
            return false;
#endif
        } else {
            fast_df2_rope_table_kernel<<<eff_rows, 64, 0, st>>>(s_pos, eff_rows, sw.d_rope_inv, im.rt_blk);
        }
        if (fuse_q) {
            if (sw.use_u8_g32) {
                if (!carve_g32(N, eff_rows)) return false;
                fast_df2_rms_norm_quant_u8g32_kernel<<<eff_rows, 256, 0, st>>>(im.h, sw.layers[0].input_norm, im.xn,
                                                                        g32_u32, g32_meta, N, eps);
            } else {
                if (!carve_cx(N, eff_rows, cx_u32, cx_sc, cx_su)) return false;
                fast_df2_rms_norm_quant_u8_kernel<<<eff_rows, 256, 0, st>>>(im.h, sw.layers[0].input_norm, im.xn,
                                                                     cx_u32, cx_sc, cx_su, N, eps);
            }
        } else {
            fast_df2_rms_norm_kernel<<<eff_rows, 256, 0, st>>>(im.h, sw.layers[0].input_norm, im.xn, N, eps);
        }
        if (!use_dev_args && !chk_launch("rms_norm l0")) return false;
        for (int l = 0; l < L; ++l) {
        const auto& W = sw.layers[static_cast<size_t>(l)];
        if (!fuse_q) {
            if (!quant(im.xn, N, eff_rows)) return false;
        }
        if (!linear(W.attn_conv_proj, W.attn_conv_proj_u4, im.dyn)) return false;
        if (fuse_q) {
            if (sw.use_u8_g32) {
                if (!carve_g32(N, eff_rows)) return false;
                fast_df2_conv_prepare_quant_u8g32_kernel<<<eff_rows, 256, 0, st>>>(
                    im.xn, im.dyn, dyn_stride, W.attn_conv_base, g32_u32, g32_meta, N, G);
            } else {
                if (!carve_cx(N, eff_rows, cx_u32, cx_sc, cx_su)) return false;
                fast_df2_conv_prepare_quant_u8_kernel<<<eff_rows, 256, 0, st>>>(
                    im.xn, im.dyn, dyn_stride, W.attn_conv_base, cx_u32, cx_sc, cx_su, N, G);
            }
        } else {
            fast_df2_conv_prepare_kernel<<<dim3(N / 256, eff_rows), 256, 0, st>>>(im.xn, im.dyn, dyn_stride, W.attn_conv_base,
                                                                           im.xc, N, G);
            if (!quant(im.xc, N, eff_rows)) return false;
        }
        if (!linear(W.qkv_proj, W.qkv_proj_u4, im.qkv)) return false;
        fast_df2_norm_rope_qkv_split_kernel<<<dim3(eff_rows, im.cfg.num_heads + 2 * im.cfg.num_kv_heads), 128, 0, st>>>(
            im.qkv, W.q_norm, W.k_norm, im.rt_blk, im.qn, im.kblk, im.v,
            im.cfg.num_heads, im.cfg.num_kv_heads, eps);
        if (use_splitk) {
            if (use_dev_args) {
#if defined(CUDART_VERSION)
                fast_df2_gqa_attn_splitk_part_d_kernel<<<dim3(eff_rows, im.cfg.num_kv_heads, q_groups * kFastDf2AttnSplitK), 128, 0, st>>>(
                    im.qn, im.kring[l], im.vring[l], im.kblk, im.v, im.tag,
                    im.attn_part_m, im.attn_part_l, im.attn_part_o, im.d_draft_args, kRing, win,
                    im.cfg.num_heads, im.cfg.num_kv_heads, eff_rows, causal);
#else
                return false;
#endif
            } else {
                fast_df2_gqa_attn_splitk_part_kernel<<<dim3(eff_rows, im.cfg.num_kv_heads, q_groups * kFastDf2AttnSplitK), 128, 0, st>>>(
                    im.qn, im.kring[l], im.vring[l], im.kblk, im.v, im.tag,
                    im.attn_part_m, im.attn_part_l, im.attn_part_o, s_pos, epoch_i, kRing, win,
                    im.cfg.num_heads, im.cfg.num_kv_heads, eff_rows, causal);
            }
            fast_df2_gqa_attn_splitk_merge_kernel<<<dim3(eff_rows, im.cfg.num_kv_heads, q_groups), 128, 0, st>>>(
                im.attn_part_m, im.attn_part_l, im.attn_part_o, im.ao,
                im.cfg.num_heads, im.cfg.num_kv_heads);
        } else {
            if (use_dev_args) {
#if defined(CUDART_VERSION)
                fast_df2_gqa_attn_0spill_d_kernel<<<dim3(eff_rows, im.cfg.num_kv_heads, q_groups), 128, 0, st>>>(
                    im.qn, im.kring[l], im.vring[l], im.kblk, im.v, im.tag, im.ao, im.d_draft_args, kRing, win,
                    im.cfg.num_heads, im.cfg.num_kv_heads, eff_rows, causal);
#else
                return false;
#endif
            } else {
                fast_df2_gqa_attn_0spill_kernel<<<dim3(eff_rows, im.cfg.num_kv_heads, q_groups), 128, 0, st>>>(
                    im.qn, im.kring[l], im.vring[l], im.kblk, im.v, im.tag, im.ao, s_pos, epoch_i, kRing, win,
                    im.cfg.num_heads, im.cfg.num_kv_heads, eff_rows, causal);
            }
        }
        if (!use_dev_args && !chk_launch("attn")) return false;
        if (!quant(im.ao, HQ, eff_rows)) return false;
        if (!linear(W.o_proj, W.o_proj_u4, im.o)) return false;
        if (fuse_q) {
            if (sw.use_u8_g32) {
                if (!carve_g32(N, eff_rows)) return false;
                fast_df2_conv_res_rms_quant_u8g32_kernel<<<eff_rows, 256, 0, st>>>(
                    im.o, im.dyn, dyn_stride, W.attn_conv_base + 2 * N, im.h, W.post_attn_norm, im.xn,
                    g32_u32, g32_meta, N, G, eps);
            } else {
                if (!carve_cx(N, eff_rows, cx_u32, cx_sc, cx_su)) return false;
                fast_df2_conv_res_rms_quant_u8_kernel<<<eff_rows, 256, 0, st>>>(
                    im.o, im.dyn, dyn_stride, W.attn_conv_base + 2 * N, im.h, W.post_attn_norm, im.xn,
                    cx_u32, cx_sc, cx_su, N, G, eps);
            }
        } else {
            fast_df2_conv_res_rms_kernel<<<eff_rows, 256, 0, st>>>(im.o, im.dyn, dyn_stride, W.attn_conv_base + 2 * N, im.h,
                                                            W.post_attn_norm, im.xn, N, G, eps);
            if (!quant(im.xn, N, eff_rows)) return false;
        }
        if (!linear(W.mlp_conv_proj, W.mlp_conv_proj_u4, im.dyn)) return false;
        if (fuse_q) {
            if (sw.use_u8_g32) {
                if (!carve_g32(N, eff_rows)) return false;
                fast_df2_conv_prepare_quant_u8g32_kernel<<<eff_rows, 256, 0, st>>>(
                    im.xn, im.dyn, dyn_stride, W.mlp_conv_base, g32_u32, g32_meta, N, G);
            } else {
                if (!carve_cx(N, eff_rows, cx_u32, cx_sc, cx_su)) return false;
                fast_df2_conv_prepare_quant_u8_kernel<<<eff_rows, 256, 0, st>>>(
                    im.xn, im.dyn, dyn_stride, W.mlp_conv_base, cx_u32, cx_sc, cx_su, N, G);
            }
        } else {
            fast_df2_conv_prepare_kernel<<<dim3(N / 256, eff_rows), 256, 0, st>>>(im.xn, im.dyn, dyn_stride, W.mlp_conv_base,
                                                                           im.xc, N, G);
            if (!quant(im.xc, N, eff_rows)) return false;
        }
        if (!linear(W.gu_proj, W.gu_proj_u4, im.gu)) return false;
        if (fuse_q) {
            if (sw.use_u8_g32) {
                if (!carve_g32(I, eff_rows)) return false;
                fast_df2_swiglu_quant_u8g32_kernel<<<eff_rows, 256, 0, st>>>(im.gu, g32_u32, g32_meta, I, eff_rows);
            } else {
                if (!carve_cx(I, eff_rows, cx_u32, cx_sc, cx_su)) return false;
                fast_df2_swiglu_quant_u8_kernel<<<eff_rows, 256, 0, st>>>(im.gu, cx_u32, cx_sc, cx_su, I, eff_rows);
            }
        } else {
            fast_df2_swiglu_fused_kernel<<<dim3((I + 255) / 256, eff_rows), 256, 0, st>>>(im.gu, im.swi, I, eff_rows);
            if (!quant(im.swi, I, eff_rows)) return false;
        }
        if (!linear(W.down_proj, W.down_proj_u4, im.mlp)) return false;
        const float* next_gamma = (l + 1 < L) ? sw.layers[static_cast<size_t>(l + 1)].input_norm : sw.final_norm;
        float* next_out = (l + 1 < L) ? im.xn : im.fn;
        if (fuse_q && (l + 1 < L)) {
            if (sw.use_u8_g32) {
                if (!carve_g32(N, eff_rows)) return false;
                fast_df2_conv_res_rms_quant_u8g32_kernel<<<eff_rows, 256, 0, st>>>(
                    im.mlp, im.dyn, dyn_stride, W.mlp_conv_base + 2 * N, im.h, next_gamma, next_out,
                    g32_u32, g32_meta, N, G, eps);
            } else {
                if (!carve_cx(N, eff_rows, cx_u32, cx_sc, cx_su)) return false;
                fast_df2_conv_res_rms_quant_u8_kernel<<<eff_rows, 256, 0, st>>>(
                    im.mlp, im.dyn, dyn_stride, W.mlp_conv_base + 2 * N, im.h, next_gamma, next_out,
                    cx_u32, cx_sc, cx_su, N, G, eps);
            }
        } else {
            fast_df2_conv_res_rms_kernel<<<eff_rows, 256, 0, st>>>(im.mlp, im.dyn, dyn_stride, W.mlp_conv_base + 2 * N, im.h,
                                                            next_gamma, next_out, N, G, eps);
        }
        if (!use_dev_args && !chk_launch("layer conv_res_rms")) return false;
        }

    profg.mark(2, st);
    const float* mask_rows = im.fn + N;
    if (sw.head_is_u3) {
        if (!imma_u4_dense_decode(sw.head_u4, mask_rows, im.logits, nd, st, im.scratch, im.scratch_bytes, nullptr,
                                  sw.head_scale)) {
            err = "MusaFastDflash2: U3 lm_head decode failed";
            return false;
        }
    } else if (sw.head_type == 0u || sw.head_type == 30u) {
        const int is_bf16 = (sw.head_type == 30u) ? 1 : 0;
        fast_df2_head_f32_bf16_kernel<<<dim3(static_cast<unsigned>(sw.head_rows), static_cast<unsigned>(nd)), 256, 0, st>>>(
            static_cast<const uint8_t*>(sw.head_w), is_bf16, mask_rows, im.logits, N, static_cast<int>(sw.head_rows),
            nd, sw.head_scale);
        if (!use_dev_args && !chk_launch("head f32/bf16")) return false;
    } else {
        strata::kernels::native_quantize_q8_1(mask_rows, im.xq_head, N, nd, st);
        strata::kernels::native_mmvq(static_cast<int>(sw.head_type), sw.head_w, im.xq_head, im.logits, N,
                                     static_cast<int>(sw.head_rows), nd, st);
        if (!use_dev_args && !chk_launch("native_mmvq head")) return false;
        if (sw.head_scale != 1.0f) {
            const size_t cnt = static_cast<size_t>(nd) * static_cast<size_t>(sw.head_rows);
            const unsigned blocks = static_cast<unsigned>((cnt + 255u) / 256u);
            fast_df2_scale_inplace_kernel<<<blocks, 256, 0, st>>>(im.logits, sw.head_scale, cnt);
        }
    }
    if (!quant(mask_rows, N, nd)) return false;
    if (!linear_u8(sw.sel_proj_w, im.hsel)) return false;

    profg.mark(3, st);
    const int64_t n_vocab = sw.head_rows;
    float* cval = reinterpret_cast<float*>(im.top_scratch);
    int32_t* cidx = reinterpret_cast<int32_t*>(cval + static_cast<size_t>(kMaxDrafts) *
                                                         static_cast<size_t>(kFastDf2TopCands));
    const bool topk_b16 = musa_fast_df2_topk_b16_enabled();
    if (topk_b16) {
        fast_df2_topk16_part_256t_b16_kernel<<<dim3(nd, kFastDf2TopB16Blocks), kFastDf2TopPart256Threads, 0, st>>>(
            im.logits, n_vocab, cval, cidx);
    } else if (musa_fast_df2_part256_enabled()) {
        fast_df2_topk16_part_256t_kernel<<<dim3(nd, kFastDf2TopBlocks), kFastDf2TopPart256Threads, 0, st>>>(
            im.logits, n_vocab, cval, cidx);
    } else {
        fast_df2_topk16_part_kernel<<<dim3(nd, kFastDf2TopBlocks), kFastDf2TopPartThreads, 0, st>>>(im.logits, n_vocab,
                                                                                                     cval, cidx);
    }
    profg.mark(5, st);
    if (topk_b16) {
        fast_df2_topk16_merge_b16_kernel<<<nd, 256, 0, st>>>(cval, cidx, im.topval, im.toptok);
    } else {
        fast_df2_topk16_merge_kernel<<<nd, 256, 0, st>>>(cval, cidx, im.topval, im.toptok);
    }
    profg.mark(6, st);
    if (use_dev_args) {
#if defined(CUDART_VERSION)
        fast_df2_select_d_kernel<<<1, 256, 0, st>>>(im.hsel, im.topval, im.toptok, sw.pred_cb, sw.succ_cb, 256, nd,
                                                    im.cfg.vocab_size, im.cfg.output_multiplier, im.cfg.logit_softcap,
                                                    im.d_draft_args, im.out_tok, im.out_prob);
#else
        return false;
#endif
    } else {
        fast_df2_select_kernel<<<1, 256, 0, st>>>(im.hsel, im.topval, im.toptok, sw.pred_cb, sw.succ_cb, 256, nd,
                                                  im.cfg.vocab_size, im.cfg.output_multiplier, im.cfg.logit_softcap,
                                                  anchor, im.out_tok, im.out_prob);
    }
    if (!use_dev_args && !chk_launch("select")) return false;
    return true;
    };

#if defined(CUDART_VERSION)
    bool did_graph = false;
    const bool want_graph = musa_fast_df2_graph_enabled() && !im.draft_graph_disabled && !profg.on &&
                            im.h_draft_args && im.d_draft_args && fuse_q && sw.head_is_u3 &&
                            (B == 8) && (nd >= 1 && nd <= 7);
    if (want_graph) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
            const int sk = use_splitk ? 1 : 0;
            const int slot_k = nd - 1;
            im.h_draft_args->anchor_pos = s_pos;
            im.h_draft_args->epoch = epoch_i;
            im.h_draft_args->anchor_tok = anchor;
            if (cudaMemcpyAsync(im.d_draft_args, im.h_draft_args, sizeof(FastDf2DraftArgs),
                                cudaMemcpyHostToDevice, st) != cudaSuccess) {
                (void)cudaGetLastError();
                err = "MusaFastDflash2: draft_args upload failed";
                return false;
            }
            if (!im.draft_exec[sk][slot_k]) {
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t gx = nullptr;
                if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    const bool body_ok = run_draft_body(true);
                    const cudaError_t end_e = cudaStreamEndCapture(st, &gr);
                    if (body_ok && end_e == cudaSuccess && gr != nullptr &&
                        cudaGraphInstantiate(&gx, gr, nullptr, nullptr, 0) == cudaSuccess && gx != nullptr) {
                        im.draft_exec[sk][slot_k] = gx;
                    } else {
                        (void)cudaGetLastError();
                        im.draft_graph_disabled = true;
                        if (gx) (void)cudaGraphExecDestroy(gx);
                    }
                    if (gr) (void)cudaGraphDestroy(gr);
                } else {
                    (void)cudaGetLastError();
                    im.draft_graph_disabled = true;
                }
            }
            if (im.draft_exec[sk][slot_k]) {
                if (cudaGraphLaunch(im.draft_exec[sk][slot_k], st) != cudaSuccess) {
                    (void)cudaGetLastError();
                    err = "MusaFastDflash2: cudaGraphLaunch failed";
                    return false;
                }
                did_graph = true;
            }
        } else {
            (void)cudaGetLastError();
        }
    }
    if (!did_graph && !run_draft_body(false)) return false;
#else
    if (!run_draft_body(false)) return false;
#endif
    profg.mark(4, st);

    if (im.async_enqueue_only) {
        return true;
    }

    const cudaError_t se = cudaStreamSynchronize(st);
    if (se != cudaSuccess) {
        (void)cudaGetLastError();
        err = std::string("MusaFastDflash2: draft sync: ") + cudaGetErrorString(se);
        return false;
    }
    profg.finish(sw.use_u4, n_new, ndraft, st);
    std::vector<int32_t> h_tok(static_cast<size_t>(nd));
    std::vector<float> h_prob(static_cast<size_t>(nd));
    if (cudaMemcpy(h_tok.data(), im.out_tok, static_cast<size_t>(nd) * sizeof(int32_t), cudaMemcpyDeviceToHost) !=
            cudaSuccess ||
        cudaMemcpy(h_prob.data(), im.out_prob, static_cast<size_t>(nd) * sizeof(float), cudaMemcpyDeviceToHost) !=
            cudaSuccess) {
        (void)cudaGetLastError();
        err = "MusaFastDflash2: output copy failed";
        return false;
    }
    for (int i = 0; i < kMaxDrafts; ++i) {
        if (i < nd) {
            if (drafts) drafts[i] = h_tok[static_cast<size_t>(i)];
            if (probs) probs[i] = h_prob[static_cast<size_t>(i)];
        } else {
            if (drafts) drafts[i] = 0;
            if (probs) probs[i] = 0.0f;
        }
    }
    return true;
}

bool MusaFastDflash2::draft_launch(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int ndraft,
                                   void* wait_stream, std::string& err) {
    if (!impl_ || !impl_->loaded || !impl_->shared) {
        err = "MusaFastDflash2: not loaded";
        return false;
    }
    Impl& im = *impl_;
    const Impl::SharedWeights& sw = *im.shared;
    if (!im.bound_embed || !im.bound_head || !sw.bound_embed || !sw.bound_head) {
        err = "MusaFastDflash2: bind_host_embed() and bind_head() required before draft_launch()";
        return false;
    }
    if (im.draft_inflight) {
        err = "MusaFastDflash2: draft_launch already inflight; call draft_finish() first";
        return false;
    }
    if (!im.cs || !im.ev_wait || !im.ev_done || !im.h_out_tok || !im.h_out_prob) {
        err = "MusaFastDflash2: async slot resources not initialized";
        return false;
    }
    if (n_new < 0 || n_new > kMaxRows) {
        err = "MusaFastDflash2: n_new must be in 0..8";
        return false;
    }
    if (n_new > 0 && !taps_dev) {
        err = "MusaFastDflash2: taps_dev is null with n_new > 0";
        return false;
    }
    if (pos0 < 0) {
        err = "MusaFastDflash2: negative pos0";
        return false;
    }
    const int64_t s_pos = pos0 + static_cast<int64_t>(n_new);
    if (!im.cfg.use_sliding_window && s_pos > kRing) {
        err = "MusaFastDflash2: context exceeds ring capacity";
        return false;
    }
    const int max_nd = std::min(im.cfg.block_size - 1, kMaxDrafts);
    if (ndraft < 1 || ndraft > max_nd) {
        err = "MusaFastDflash2: invalid ndraft";
        return false;
    }
    if (anchor < 0) {
        err = "MusaFastDflash2: negative anchor token";
        return false;
    }

    int prev_dev = 0;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (cudaSetDevice(im.device) != cudaSuccess) {
        (void)cudaGetLastError();
        err = "MusaFastDflash2: cudaSetDevice failed";
        return false;
    }
    struct FastDf2DevRestore {
        bool ok;
        int dev;
        ~FastDf2DevRestore() {
            if (ok) (void)cudaSetDevice(dev);
        }
    } restore{have_prev, prev_dev};

    if (wait_stream != nullptr && static_cast<cudaStream_t>(wait_stream) != im.cs) {
        cudaStream_t ws = static_cast<cudaStream_t>(wait_stream);
        if (cudaEventRecord(im.ev_wait, ws) != cudaSuccess ||
            cudaStreamWaitEvent(im.cs, im.ev_wait, 0) != cudaSuccess) {
            (void)cudaGetLastError();
            err = "MusaFastDflash2: draft_launch wait_stream event order failed";
            return false;
        }
    }

    {
        struct AsyncFlagGuard {
            bool& flag;
            ~AsyncFlagGuard() { flag = false; }
        } ag{im.async_enqueue_only};
        im.async_enqueue_only = true;
        if (!draft(taps_dev, n_new, pos0, anchor, ndraft, nullptr, nullptr, im.cs, err)) {
            return false;
        }
    }

    if (cudaMemcpyAsync(im.h_out_tok, im.out_tok, static_cast<size_t>(ndraft) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, im.cs) != cudaSuccess ||
        cudaMemcpyAsync(im.h_out_prob, im.out_prob, static_cast<size_t>(ndraft) * sizeof(float),
                        cudaMemcpyDeviceToHost, im.cs) != cudaSuccess ||
        cudaEventRecord(im.ev_done, im.cs) != cudaSuccess) {
        (void)cudaGetLastError();
        err = "MusaFastDflash2: draft_launch async D2H/event record failed";
        return false;
    }
    im.draft_inflight = true;
    im.inflight_ndraft = ndraft;
    return true;
}

bool MusaFastDflash2::draft_finish(int ndraft, int32_t* drafts, float* probs, std::string& err) {
    if (!impl_ || !impl_->loaded) {
        err = "MusaFastDflash2: not loaded";
        return false;
    }
    Impl& im = *impl_;
    if (!im.draft_inflight) {
        err = "MusaFastDflash2: draft_finish called without active draft_launch";
        return false;
    }
    if (ndraft != im.inflight_ndraft) {
        err = "MusaFastDflash2: draft_finish ndraft mismatch";
        return false;
    }
    int prev_dev = 0;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (cudaSetDevice(im.device) != cudaSuccess) {
        (void)cudaGetLastError();
        err = "MusaFastDflash2: cudaSetDevice failed";
        return false;
    }
    struct FastDf2DevRestore {
        bool ok;
        int dev;
        ~FastDf2DevRestore() {
            if (ok) (void)cudaSetDevice(dev);
        }
    } restore{have_prev, prev_dev};

    const cudaError_t se = cudaEventSynchronize(im.ev_done);
    im.draft_inflight = false;
    im.inflight_ndraft = 0;
    if (se != cudaSuccess) {
        (void)cudaGetLastError();
        err = std::string("MusaFastDflash2: draft_finish event sync: ") + cudaGetErrorString(se);
        return false;
    }
    for (int i = 0; i < kMaxDrafts; ++i) {
        if (i < ndraft) {
            if (drafts) drafts[i] = im.h_out_tok[i];
            if (probs) probs[i] = im.h_out_prob[i];
        } else {
            if (drafts) drafts[i] = 0;
            if (probs) probs[i] = 0.0f;
        }
    }
    return true;
}

void MusaFastDflash2::reset() {
    if (!impl_ || !impl_->loaded) return;
    Impl& im = *impl_;
    if (im.draft_inflight && im.ev_done) {
        int prev_dev = 0;
        const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        if (cudaSetDevice(im.device) == cudaSuccess) {
            if (cudaEventSynchronize(im.ev_done) != cudaSuccess) (void)cudaGetLastError();
            if (have_prev) (void)cudaSetDevice(prev_dev);
        } else {
            (void)cudaGetLastError();
        }
        im.draft_inflight = false;
        im.inflight_ndraft = 0;
    }
    ++im.epoch;
    if (im.epoch == 0) {
        int prev_dev = 0;
        const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        if (cudaSetDevice(im.device) == cudaSuccess) {
            if (im.tag) {
                if (cudaMemsetAsync(im.tag, 0xff, static_cast<size_t>(kRing) * sizeof(int64_t), im.cs) != cudaSuccess) {
                    (void)cudaGetLastError();
                }
                if (cudaStreamSynchronize(im.cs) != cudaSuccess) (void)cudaGetLastError();
            }
            if (have_prev) (void)cudaSetDevice(prev_dev);
        } else {
            (void)cudaGetLastError();
        }
        im.epoch = 1;
    }
}

bool MusaFastDflash2::loaded() const noexcept { return impl_ && impl_->loaded; }

const MusaFastDflash2Config& MusaFastDflash2::config() const noexcept { return impl_->cfg; }

void* MusaFastDflash2::stream() const noexcept {
    return (impl_ && impl_->cs) ? static_cast<void*>(impl_->cs) : nullptr;
}

size_t MusaFastDflash2::vram_bytes() const noexcept {
    if (!impl_) return 0;
    size_t total = impl_->slot_vram + ((impl_->owns_shared_vram && impl_->shared) ? impl_->shared->vram : 0u);
    if (slot1_impl_) total += slot1_impl_->slot_vram;
    return total;
}

void* MusaFastDflash2::stream_slot(int slot) const noexcept {
    if (slot == 0) return stream();
    if (slot != 1 || !slot1_impl_ || !slot1_impl_->cs) return nullptr;
    return static_cast<void*>(slot1_impl_->cs);
}

size_t MusaFastDflash2::vram_bytes_slot(int slot) const noexcept {
    if (!impl_) return 0;
    if (slot == 0) {
        return impl_->slot_vram + ((impl_->owns_shared_vram && impl_->shared) ? impl_->shared->vram : 0u);
    }
    if (slot == 1 && slot1_impl_) return slot1_impl_->slot_vram;
    return 0;
}

bool MusaFastDflash2::context_slot(int slot, const float* taps_dev, int64_t n, int64_t pos0,
                                   void* stream, std::string& err) {
    if (slot == 0) return context(taps_dev, n, pos0, stream, err);
    if (slot != 1) {
        err = "MusaFastDflash2: invalid slot";
        return false;
    }
    if (!ensure_slot1(err)) return false;
    Impl* saved = impl_;
    impl_ = slot1_impl_;
    const bool ok = context(taps_dev, n, pos0, stream, err);
    impl_ = saved;
    return ok;
}

bool MusaFastDflash2::draft_slot(int slot, const float* taps_dev, int n_new, int64_t pos0, int32_t anchor,
                                 int ndraft, int32_t* drafts, float* probs, void* stream,
                                 std::string& err) {
    if (slot == 0) return draft(taps_dev, n_new, pos0, anchor, ndraft, drafts, probs, stream, err);
    if (slot != 1) {
        err = "MusaFastDflash2: invalid slot";
        return false;
    }
    if (!ensure_slot1(err)) return false;
    Impl* saved = impl_;
    impl_ = slot1_impl_;
    const bool ok = draft(taps_dev, n_new, pos0, anchor, ndraft, drafts, probs, stream, err);
    impl_ = saved;
    return ok;
}

bool MusaFastDflash2::draft_launch_slot(int slot, const float* taps_dev, int n_new, int64_t pos0,
                                        int32_t anchor, int ndraft, void* wait_stream,
                                        std::string& err) {
    if (slot == 0) return draft_launch(taps_dev, n_new, pos0, anchor, ndraft, wait_stream, err);
    if (slot != 1) {
        err = "MusaFastDflash2: invalid slot";
        return false;
    }
    if (!ensure_slot1(err)) return false;
    Impl* saved = impl_;
    impl_ = slot1_impl_;
    const bool ok = draft_launch(taps_dev, n_new, pos0, anchor, ndraft, wait_stream, err);
    impl_ = saved;
    return ok;
}

bool MusaFastDflash2::draft_finish_slot(int slot, int ndraft, int32_t* drafts, float* probs,
                                        std::string& err) {
    if (slot == 0) return draft_finish(ndraft, drafts, probs, err);
    if (slot != 1) {
        err = "MusaFastDflash2: invalid slot";
        return false;
    }
    if (!slot1_impl_ && !ensure_slot1(err)) return false;
    Impl* saved = impl_;
    impl_ = slot1_impl_;
    const bool ok = draft_finish(ndraft, drafts, probs, err);
    impl_ = saved;
    return ok;
}

void MusaFastDflash2::reset_slot(int slot) {
    if (slot == 0) {
        reset();
        return;
    }
    if (slot != 1 || !slot1_impl_) return;
    Impl* saved = impl_;
    impl_ = slot1_impl_;
    reset();
    impl_ = saved;
}

} // namespace herd::grouped_moe

#endif // defined(__MUSA_BUILD__)

#endif // HERD_MUSA_FAST_DFLASH2_HIP
