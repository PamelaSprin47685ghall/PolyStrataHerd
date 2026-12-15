#ifndef HERD_MUSA_FAST_DFLASH2_HIP
#define HERD_MUSA_FAST_DFLASH2_HIP

#include "musa_fast_dflash2.hpp"

#if defined(__MUSA_BUILD__)

#include <cuda_fp16.h>
#include <cuda_runtime.h>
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
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace herd::grouped_moe {
namespace {

constexpr int kFastDf2TopBlocks = 64;
constexpr int kFastDf2TopPartThreads = 32;
constexpr int kFastDf2TopCands = kFastDf2TopBlocks * 16;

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
    const float scale = rsqrtf(s_red[0] / (float)n + eps);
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
    const float scale = rsqrtf(s_red[0] / (float)h_dim + eps);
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
    out[(size_t)b * (size_t)inter + (size_t)i] = (g / (1.0f + __expf(-g))) * u;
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

__global__ void fast_df2_rope_table_kernel(int64_t pos_base, int rows, const double* __restrict__ inv_tab,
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
    for (int st = 64; st > 0; st >>= 1) {
        if (d < st) s_red[d] += s_red[d + st];
        __syncthreads();
    }
    const float v = x * rsqrtf(s_red[0] / 128.0f + eps) * gamma[d];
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
    for (int st = 64; st > 0; st >>= 1) {
        if (d < st) s_red[d] += s_red[d + st];
        __syncthreads();
    }
    const float v = x * rsqrtf(s_red[0] / 128.0f + eps) * gk[d];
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
    const float scale = rsqrtf(128.0f);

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
        const float alpha = (m_max == -INFINITY) ? 0.0f : __expf(m_max - tmax);
        l_sum *= alpha;
        acc_o.x *= alpha;
        acc_o.y *= alpha;
        acc_o.z *= alpha;
        acc_o.w *= alpha;
        if (vmask & 1u) {
            const float pw = __expf(sc0 - tmax);
            l_sum += pw;
            const float4 vv = v_base[o0 + (size_t)lane];
            acc_o.x = fmaf(pw, vv.x, acc_o.x);
            acc_o.y = fmaf(pw, vv.y, acc_o.y);
            acc_o.z = fmaf(pw, vv.z, acc_o.z);
            acc_o.w = fmaf(pw, vv.w, acc_o.w);
        }
        if (vmask & 2u) {
            const float pw = __expf(sc1 - tmax);
            l_sum += pw;
            const float4 vv = v_base[o1 + (size_t)lane];
            acc_o.x = fmaf(pw, vv.x, acc_o.x);
            acc_o.y = fmaf(pw, vv.y, acc_o.y);
            acc_o.z = fmaf(pw, vv.z, acc_o.z);
            acc_o.w = fmaf(pw, vv.w, acc_o.w);
        }
        if (vmask & 4u) {
            const float pw = __expf(sc2 - tmax);
            l_sum += pw;
            const float4 vv = v_base[o2 + (size_t)lane];
            acc_o.x = fmaf(pw, vv.x, acc_o.x);
            acc_o.y = fmaf(pw, vv.y, acc_o.y);
            acc_o.z = fmaf(pw, vv.z, acc_o.z);
            acc_o.w = fmaf(pw, vv.w, acc_o.w);
        }
        if (vmask & 8u) {
            const float pw = __expf(sc3 - tmax);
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

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float4* ao4 = reinterpret_cast<float4*>(
        ao + ((size_t)b * (size_t)n_heads + (size_t)qh) * 128u);
    ao4[lane] = make_float4(acc_o.x * inv_l, acc_o.y * inv_l, acc_o.z * inv_l, acc_o.w * inv_l);
}

__global__ void __launch_bounds__(kFastDf2TopPartThreads)
fast_df2_topk16_part_kernel(const float* __restrict__ logits, int64_t n_vocab,
                            float* __restrict__ cval, int32_t* __restrict__ cidx) {
    __shared__ float sv[kFastDf2TopPartThreads][16];
    __shared__ int32_t si[kFastDf2TopPartThreads][16];
    __shared__ float s_val[kFastDf2TopPartThreads];
    __shared__ int32_t s_idx[kFastDf2TopPartThreads];
    __shared__ int32_t s_tid[kFastDf2TopPartThreads];
    __shared__ int32_t s_win;

    const int row = int(blockIdx.x);
    const int blk = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int64_t cs = (n_vocab + (int64_t)kFastDf2TopBlocks - 1) / (int64_t)kFastDf2TopBlocks;
    const int64_t c0 = (int64_t)blk * cs;
    const int64_t c1 = (c0 + cs < n_vocab) ? (c0 + cs) : n_vocab;
    const float* lrow = logits + (size_t)row * (size_t)n_vocab;

#pragma unroll
    for (int j = 0; j < 16; ++j) {
        sv[tid][j] = -INFINITY;
        si[tid][j] = 0x7fffffff;
    }

    // Wave X16-A: Register-cached tail threshold filters >99.9% vocab with zero SMEM reads/writes,
    // combined with 128-bit float4 vectorized logit loads on 4-aligned chunks.
    float thresh_v = -INFINITY;
    int32_t thresh_i = 0x7fffffff;
    auto consider = [&](float v, int32_t id) {
        if (!fast_df2_better_cand(v, id, thresh_v, thresh_i)) return;
        float cv = v;
        int32_t ci = id;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (fast_df2_better_cand(cv, ci, sv[tid][j], si[tid][j])) {
                const float tv = sv[tid][j];
                const int32_t ti = si[tid][j];
                sv[tid][j] = cv;
                si[tid][j] = ci;
                cv = tv;
                ci = ti;
            }
        }
        thresh_v = sv[tid][15];
        thresh_i = si[tid][15];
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
            consider(v4.x, base_id + 0);
            consider(v4.y, base_id + 1);
            consider(v4.z, base_id + 2);
            consider(v4.w, base_id + 3);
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

    int head = 0;
    for (int k = 0; k < 16; ++k) {
        s_val[tid] = (head < 16) ? sv[tid][head] : -INFINITY;
        s_idx[tid] = (head < 16) ? si[tid][head] : 0x7fffffff;
        s_tid[tid] = tid;
        __syncthreads();
        for (int st = kFastDf2TopPartThreads / 2; st > 0; st >>= 1) {
            if (tid < st && fast_df2_better_cand(s_val[tid + st], s_idx[tid + st], s_val[tid], s_idx[tid])) {
                s_val[tid] = s_val[tid + st];
                s_idx[tid] = s_idx[tid + st];
                s_tid[tid] = s_tid[tid + st];
            }
            __syncthreads();
        }
        if (tid == 0) {
            const size_t o = ((size_t)row * (size_t)kFastDf2TopBlocks + (size_t)blk) * 16u + (size_t)k;
            cval[o] = s_val[0];
            cidx[o] = (s_val[0] == -INFINITY) ? -1 : s_idx[0];
            s_win = s_tid[0];
        }
        __syncthreads();
        if (tid == s_win) ++head;
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256)
fast_df2_topk16_merge_kernel(const float* __restrict__ cval, const int32_t* __restrict__ cidx,
                             float* __restrict__ val, int32_t* __restrict__ tok) {
    __shared__ float sv[kFastDf2TopCands];
    __shared__ int32_t si[kFastDf2TopCands];
    __shared__ float s_red_v[256];
    __shared__ int32_t s_red_i[256];

    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    for (int i = tid; i < kFastDf2TopCands; i += 256) {
        sv[i] = cval[(size_t)row * (size_t)kFastDf2TopCands + (size_t)i];
        si[i] = cidx[(size_t)row * (size_t)kFastDf2TopCands + (size_t)i];
    }
    __syncthreads();

    float prev_v = INFINITY;
    int32_t prev_id = -1;
    for (int k = 0; k < 16; ++k) {
        float bv = -INFINITY;
        int32_t bi = 0x7fffffff;
        for (int i = tid; i < kFastDf2TopCands; i += 256) {
            const int32_t idx = si[i];
            if (idx < 0) continue;
            const float v = sv[i];
            if (!((v < prev_v) || (v == prev_v && idx > prev_id))) continue;
            if (fast_df2_better_cand(v, idx, bv, bi)) {
                bv = v;
                bi = idx;
            }
        }
        s_red_v[tid] = bv;
        s_red_i[tid] = bi;
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st && fast_df2_better_cand(s_red_v[tid + st], s_red_i[tid + st], s_red_v[tid], s_red_i[tid])) {
                s_red_v[tid] = s_red_v[tid + st];
                s_red_i[tid] = s_red_i[tid + st];
            }
            __syncthreads();
        }
        const float wv = s_red_v[0];
        const int32_t wi = s_red_i[0];
        if (tid == 0) {
            val[(size_t)row * 16u + (size_t)k] = wv;
            tok[(size_t)row * 16u + (size_t)k] = (wv == -INFINITY) ? 0 : wi;
        }
        prev_v = wv;
        prev_id = wi;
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
        for (int j = 0; j < 16; ++j) {
            const int32_t tj = tok[(size_t)i * 16u + (size_t)j];
            const bool valid = (tj >= 0) && ((int64_t)tj < vocab_size);
            float prod = 0.0f;
            if (valid) {
                const uint16_t sb = succ_cb[(size_t)tj * 256u + (size_t)tid];
                const float sv = __uint_as_float(static_cast<uint32_t>(sb) << 16);
                prod = sv * s_vp[tid];
            }
            s_red[tid] = prod;
            __syncthreads();
            for (int st = 128; st > 0; st >>= 1) {
                if (tid < st) s_red[tid] += s_red[tid + st];
                __syncthreads();
            }
            if (tid == 0) {
                float sc = valid ? (unary[(size_t)i * 16u + (size_t)j] * out_mult + s_red[0]) : -INFINITY;
                if (valid && softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
                s_sc[j] = sc;
            }
            __syncthreads();
        }
        if (tid == 0) {
            int bj = 0;
            float bv = s_sc[0];
            for (int j = 1; j < 16; ++j) {
                const int32_t tj = tok[(size_t)i * 16u + (size_t)j];
                const int32_t bj_tok = tok[(size_t)i * 16u + (size_t)bj];
                if (s_sc[j] > bv || (s_sc[j] == bv && tj < bj_tok)) {
                    bv = s_sc[j];
                    bj = j;
                }
            }
            float z = 0.0f;
            for (int j = 0; j < 16; ++j) {
                if (s_sc[j] != -INFINITY) z += __expf(s_sc[j] - bv);
            }
            const int32_t ot = tok[(size_t)i * 16u + (size_t)bj];
            out_tok[i] = ot;
            out_prob[i] = (z > 0.0f) ? (1.0f / z) : 0.0f;
            s_prev = (ot >= 0 && (int64_t)ot < vocab_size) ? ot : 0;
        }
        __syncthreads();
    }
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

struct MusaFastDflash2::Impl {
    struct LayerW {
        ImmaU8Meta attn_conv_proj{};
        ImmaU8Meta mlp_conv_proj{};
        ImmaU8Meta qkv_proj{};
        ImmaU8Meta kv_proj{};
        ImmaU8Meta o_proj{};
        ImmaU8Meta gu_proj{};
        ImmaU8Meta down_proj{};
        const float* input_norm = nullptr;
        const float* post_attn_norm = nullptr;
        const float* q_norm = nullptr;
        const float* k_norm = nullptr;
        const float* attn_conv_base = nullptr;
        const float* mlp_conv_base = nullptr;
    };

    MusaFastDflash2Config cfg;
    int device = -1;
    bool loaded = false;
    bool bound_embed = false;
    bool bound_head = false;

    std::function<void(int32_t, float*)> host_embed_fn;
    float* h_anchor_emb = nullptr;
    float* d_anchor_emb = nullptr;
    float* d_mask_emb = nullptr;

    bool head_is_u3 = false;
    ImmaU4DenseMeta head_u4{};
    const void* head_w = nullptr;
    uint32_t head_type = 0;
    int64_t head_rows = 0;
    float head_scale = 1.0f;
    uint8_t* xq_head = nullptr;
    size_t xq_head_bytes = 0;
    float* logits = nullptr;

    ImmaU8Meta fc_w{};
    ImmaU8Meta sel_proj_w{};
    const float* hidden_norm = nullptr;
    const float* final_norm = nullptr;
    const uint16_t* pred_cb = nullptr;
    const uint16_t* succ_cb = nullptr;
    std::vector<LayerW> layers;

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
    double* d_rope_inv = nullptr;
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
    size_t vram = 0;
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

    bool ingest_context(const float* taps_dev, int64_t n, int64_t pos0, cudaStream_t st, std::string& err) {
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
            ImmaCompactX cx{};
            if (!imma_quant_compact_u8(src, nullptr, tap_n, m, scratch, scratch_bytes, st, &cx)) {
                err = "MusaFastDflash2: context quant failed";
                return false;
            }
            if (!imma_u8_decode_prequant(fc_w, cx, fcy, st, 1.0f)) {
                err = "MusaFastDflash2: context fc failed";
                return false;
            }
            fast_df2_rms_norm_kernel<<<m, 256, 0, st>>>(fcy, hidden_norm, hctx, N, eps);
            if (!imma_quant_compact_u8(hctx, nullptr, N, m, scratch, scratch_bytes, st, &cx)) {
                err = "MusaFastDflash2: context hctx quant failed";
                return false;
            }
            fast_df2_rope_table_kernel<<<m, 64, 0, st>>>(pos0 + off, m, d_rope_inv, rt_ctx);
            for (int l = 0; l < cfg.num_layers; ++l) {
                const auto& L = layers[static_cast<size_t>(l)];
                if (!imma_u8_decode_prequant(L.kv_proj, cx, kv_ctx, st, 1.0f)) {
                    err = "MusaFastDflash2: context kv proj failed";
                    return false;
                }
                fast_df2_kv_ring_write_fused_kernel<<<dim3(m, kv_heads), 128, 0, st>>>(
                    kv_ctx, L.k_norm, rt_ctx, kring[l], vring[l], (l == 0) ? tag : nullptr, pos0 + off,
                    static_cast<int32_t>(epoch), MusaFastDflash2::kRing, kv_heads, eps);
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
    delete impl_;
    impl_ = nullptr;
}

void MusaFastDflash2::release() noexcept {
    if (!impl_) return;
    Impl& im = *impl_;
    int prev_dev = 0;
    bool have_prev = false;
    if (im.device >= 0 && cudaGetDevice(&prev_dev) == cudaSuccess) {
        have_prev = true;
        (void)cudaSetDevice(im.device);
    }
    if (im.cs) (void)cudaStreamSynchronize(im.cs);
    for (size_t i = 0; i < im.owned_dev.size(); ++i) {
        if (im.owned_dev[i]) (void)cudaFree(im.owned_dev[i]);
    }
    im.owned_dev.clear();
    for (size_t i = 0; i < im.owned_host.size(); ++i) {
        if (im.owned_host[i]) (void)cudaFreeHost(im.owned_host[i]);
    }
    im.owned_host.clear();
    if (im.cs) {
        (void)cudaStreamDestroy(im.cs);
        im.cs = nullptr;
    }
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
        if (im.cs) {
            (void)cudaStreamDestroy(im.cs);
            im.cs = nullptr;
        }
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

    if (cudaStreamCreateWithFlags(&im.cs, cudaStreamNonBlocking) != cudaSuccess) {
        (void)cudaGetLastError();
        return fail("MusaFastDflash2: failed creating internal stream");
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
        const size_t bytes = imma_u8_bytes(n_in, n_out);
        if (bytes == 0) {
            err = "MusaFastDflash2: ineligible U8 shape for " + name;
            return false;
        }
        std::vector<uint8_t> packed(bytes, 0);
        imma_pack_u8_rows(f32.data(), packed.data(), n_in, n_out, 0, n_out);
        void* dev_ptr = nullptr;
        if (!im.alloc_dev(dev_ptr, bytes, err, name.c_str())) return false;
        if (cudaMemcpy(dev_ptr, packed.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            (void)cudaGetLastError();
            err = "MusaFastDflash2: cudaMemcpy failed for " + name;
            return false;
        }
        meta = ImmaU8Meta{};
        meta.base = dev_ptr;
        meta.n_in = n_in;
        meta.n_out = n_out;
        meta.n_out_padded = n_out;
        meta.scales_off = imma_u8_scales_off(n_in, n_out);
        meta.wsums_off = imma_u8_wsums_off(n_in, n_out);
        meta.total_bytes = bytes;
        meta.orig_type = 0;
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
        const size_t bytes = imma_u8_bytes(n_in, n_out_tot);
        if (bytes == 0) {
            err = std::string("MusaFastDflash2: ineligible fused U8 shape for ") + label;
            return false;
        }
        std::vector<uint8_t> packed(bytes, 0);
        imma_pack_u8_rows(f32.data(), packed.data(), n_in, n_out_tot, 0, n_out_tot);
        void* dev_ptr = nullptr;
        if (!im.alloc_dev(dev_ptr, bytes, err, label)) return false;
        if (cudaMemcpy(dev_ptr, packed.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            (void)cudaGetLastError();
            err = std::string("MusaFastDflash2: cudaMemcpy failed for ") + label;
            return false;
        }
        meta = ImmaU8Meta{};
        meta.base = dev_ptr;
        meta.n_in = n_in;
        meta.n_out = n_out_tot;
        meta.n_out_padded = n_out_tot;
        meta.scales_off = imma_u8_scales_off(n_in, n_out_tot);
        meta.wsums_off = imma_u8_wsums_off(n_in, n_out_tot);
        meta.total_bytes = bytes;
        meta.orig_type = 0;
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
        if (!im.alloc_typed<float>(dev_ptr, f32.size(), err, name.c_str())) {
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
        if (!im.alloc_dev(dev_ptr, raw.size(), err, name.c_str())) return false;
        if (cudaMemcpy(dev_ptr, raw.data(), raw.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            (void)cudaGetLastError();
            err = "MusaFastDflash2: cudaMemcpy failed for " + name;
            return false;
        }
        out_ptr = static_cast<const uint16_t*>(dev_ptr);
        return true;
    };

    const bool gn = C.use_gemma_norm;
    if (!pack_u8_tensor("fc.weight", TAP_N, N, im.fc_w)) return fail(err);
    if (!read_f32_tensor("hidden_norm.weight", 1, N, gn, im.hidden_norm)) return fail(err);
    if (!read_f32_tensor("norm.weight", 1, N, gn, im.final_norm)) return fail(err);
    if (!pack_u8_tensor("candidate_selector.hidden_projection.weight", N, C.selector_rank, im.sel_proj_w)) {
        return fail(err);
    }
    if (!read_codebook("candidate_selector.predecessor_codebook", C.vocab_size, C.selector_rank, im.pred_cb)) {
        return fail(err);
    }
    if (!read_codebook("candidate_selector.successor_codebook", C.vocab_size, C.selector_rank, im.succ_cb)) {
        return fail(err);
    }

    im.layers.resize(static_cast<size_t>(L));
    for (int l = 0; l < L; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        auto& W = im.layers[static_cast<size_t>(l)];
        if (!read_f32_tensor(p + "input_layernorm.weight", 1, N, gn, W.input_norm)) return fail(err);
        if (!read_f32_tensor(p + "post_attention_layernorm.weight", 1, N, gn, W.post_attn_norm)) return fail(err);
        if (!read_f32_tensor(p + "self_attn.q_norm.weight", 1, C.head_dim, gn, W.q_norm)) return fail(err);
        if (!read_f32_tensor(p + "self_attn.k_norm.weight", 1, C.head_dim, gn, W.k_norm)) return fail(err);
        if (!read_f32_tensor(p + "attention_conv.base_kernel", 4, N, false, W.attn_conv_base)) return fail(err);
        if (!read_f32_tensor(p + "mlp_conv.base_kernel", 4, N, false, W.mlp_conv_base)) return fail(err);
        if (!pack_u8_tensor(p + "attention_conv.kernel_projection.weight", N, DYN_R, W.attn_conv_proj)) {
            return fail(err);
        }
        if (!pack_u8_tensor(p + "mlp_conv.kernel_projection.weight", N, DYN_R, W.mlp_conv_proj)) return fail(err);
        if (!pack_u8_concat({{p + "self_attn.q_proj.weight", HQ},
                             {p + "self_attn.k_proj.weight", KV},
                             {p + "self_attn.v_proj.weight", KV}},
                            N, "qkv_proj", W.qkv_proj)) {
            return fail(err);
        }
        if (!pack_u8_concat({{p + "self_attn.k_proj.weight", KV},
                             {p + "self_attn.v_proj.weight", KV}},
                            N, "kv_proj", W.kv_proj)) {
            return fail(err);
        }
        if (!pack_u8_tensor(p + "self_attn.o_proj.weight", HQ, N, W.o_proj)) return fail(err);
        if (!pack_u8_concat({{p + "mlp.gate_proj.weight", I},
                             {p + "mlp.up_proj.weight", I}},
                            N, "gu_proj", W.gu_proj)) {
            return fail(err);
        }
        if (!pack_u8_tensor(p + "mlp.down_proj.weight", I, N, W.down_proj)) return fail(err);
    }

    const size_t scratch_need = std::max(
        imma_compact_x_bytes(TAP_N, kMaxRows),
        std::max(imma_compact_x_bytes(I, kMaxRows), imma_compact_x_bytes(N, kMaxRows)));
    if (scratch_need == 0) return fail("MusaFastDflash2: invalid scratch size");
    im.scratch_bytes = scratch_need;
    void* sp = nullptr;
    if (!im.alloc_dev(sp, scratch_need, err, "scratch")) return fail(err);
    im.scratch = sp;

    const int B = C.block_size;
    auto alloc_floats = [&](float*& ptr, size_t count, const char* what) -> bool {
        return im.alloc_typed<float>(ptr, count, err, what);
    };
    if (!alloc_floats(im.h, static_cast<size_t>(B) * static_cast<size_t>(N), "h")) return fail(err);
    if (!alloc_floats(im.xn, static_cast<size_t>(B) * static_cast<size_t>(N), "xn")) return fail(err);
    if (!alloc_floats(im.xc, static_cast<size_t>(B) * static_cast<size_t>(N), "xc")) return fail(err);
    if (!alloc_floats(im.dyn, static_cast<size_t>(B) * static_cast<size_t>(DYN_R), "dyn")) return fail(err);
    if (!alloc_floats(im.qkv, static_cast<size_t>(B) * static_cast<size_t>(HQ + 2 * KV), "qkv")) return fail(err);
    if (!alloc_floats(im.qn, static_cast<size_t>(B) * static_cast<size_t>(HQ), "qn")) return fail(err);
    if (!alloc_floats(im.ao, static_cast<size_t>(B) * static_cast<size_t>(HQ), "ao")) return fail(err);
    if (!alloc_floats(im.v, static_cast<size_t>(B) * static_cast<size_t>(KV), "v")) return fail(err);
    if (!alloc_floats(im.kblk, static_cast<size_t>(B) * static_cast<size_t>(KV), "kblk")) return fail(err);
    if (!alloc_floats(im.kv_ctx, static_cast<size_t>(kMaxRows) * static_cast<size_t>(2 * KV), "kv_ctx")) {
        return fail(err);
    }
    if (!alloc_floats(im.o, static_cast<size_t>(B) * static_cast<size_t>(N), "o")) return fail(err);
    if (!alloc_floats(im.gu, static_cast<size_t>(B) * static_cast<size_t>(2 * I), "gu")) return fail(err);
    if (!alloc_floats(im.swi, static_cast<size_t>(B) * static_cast<size_t>(I), "swi")) return fail(err);
    if (!alloc_floats(im.mlp, static_cast<size_t>(B) * static_cast<size_t>(N), "mlp")) return fail(err);
    if (!alloc_floats(im.fcy, static_cast<size_t>(kMaxRows) * static_cast<size_t>(N), "fcy")) return fail(err);
    if (!alloc_floats(im.hctx, static_cast<size_t>(kMaxRows) * static_cast<size_t>(N), "hctx")) return fail(err);
    if (!alloc_floats(im.fn, static_cast<size_t>(B) * static_cast<size_t>(N), "fn")) return fail(err);
    if (!alloc_floats(im.rt_ctx, static_cast<size_t>(kMaxRows) * 128u, "rt_ctx")) return fail(err);
    if (!alloc_floats(im.rt_blk, static_cast<size_t>(kMaxRows) * 128u, "rt_blk")) return fail(err);

    const size_t ring_elems = static_cast<size_t>(kRing) * static_cast<size_t>(C.num_kv_heads) *
                              static_cast<size_t>(C.head_dim);
    for (int l = 0; l < L; ++l) {
        if (!alloc_floats(im.kring[l], ring_elems, "kring")) return fail(err);
        if (!alloc_floats(im.vring[l], ring_elems, "vring")) return fail(err);
    }
    if (!im.alloc_typed<int64_t>(im.tag, static_cast<size_t>(kRing), err, "tag")) {
        return fail(err);
    }
    if (cudaMemset(im.tag, 0xff, static_cast<size_t>(kRing) * sizeof(int64_t)) != cudaSuccess) {
        (void)cudaGetLastError();
        return fail("MusaFastDflash2: cudaMemset tag failed");
    }

    if (!im.alloc_typed<double>(im.d_rope_inv, 64u, err, "d_rope_inv")) {
        return fail(err);
    }
    {
        std::vector<double> inv(64);
        for (int i = 0; i < 64; ++i) {
            inv[static_cast<size_t>(i)] =
                std::pow(static_cast<double>(C.rope_theta), -static_cast<double>(2 * i) / 128.0);
        }
        if (cudaMemcpy(im.d_rope_inv, inv.data(), inv.size() * sizeof(double), cudaMemcpyHostToDevice) !=
            cudaSuccess) {
            (void)cudaGetLastError();
            return fail("MusaFastDflash2: failed copying rope_inv");
        }
    }

    if (!im.alloc_typed<int32_t>(im.out_tok, 16u, err, "out_tok")) return fail(err);
    if (!im.alloc_typed<float>(im.out_prob, 16u, err, "out_prob")) return fail(err);
    if (!im.alloc_typed<uint8_t>(
            im.top_scratch,
            static_cast<size_t>(kMaxDrafts) * static_cast<size_t>(kFastDf2TopCands) *
                (sizeof(float) + sizeof(int32_t)),
            err, "top_scratch")) {
        return fail(err);
    }
    if (!alloc_floats(im.topval, static_cast<size_t>(kMaxDrafts) * 16u, "topval")) return fail(err);
    if (!im.alloc_typed<int32_t>(im.toptok, static_cast<size_t>(kMaxDrafts) * 16u, err, "toptok")) {
        return fail(err);
    }
    if (!alloc_floats(im.hsel, static_cast<size_t>(kMaxDrafts) * 256u, "hsel")) return fail(err);
    im.xq_head_bytes = strata::kernels::native_q8_1_bytes(N, kMaxDrafts);
    if (im.xq_head_bytes == 0) return fail("MusaFastDflash2: invalid native_q8_1_bytes");
    if (!im.alloc_typed<uint8_t>(im.xq_head, im.xq_head_bytes, err, "xq_head")) {
        return fail(err);
    }

    im.cfg = C;
    im.epoch = 0;
    im.loaded = true;
    return true;
}

bool MusaFastDflash2::bind_host_embed(std::function<void(int32_t, float*)> fn, std::string& err) {
    if (!impl_ || !impl_->loaded) {
        err = "MusaFastDflash2: load() must succeed before bind_host_embed()";
        return false;
    }
    if (!fn) {
        err = "MusaFastDflash2: empty host embed callback";
        return false;
    }
    Impl& im = *impl_;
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
        void* hp = nullptr;
        if (cudaMallocHost(&hp, static_cast<size_t>(N) * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            err = "MusaFastDflash2: cudaMallocHost anchor embed failed";
            return false;
        }
        im.h_anchor_emb = static_cast<float*>(hp);
        im.owned_host.push_back(hp);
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
    if (!im.d_mask_emb) {
        if (!im.alloc_typed<float>(im.d_mask_emb, static_cast<size_t>(N), err, "d_mask_emb")) {
            return false;
        }
    }
    if (!im.d_anchor_emb) {
        if (!im.alloc_typed<float>(im.d_anchor_emb, static_cast<size_t>(N), err, "d_anchor_emb")) {
            return false;
        }
    }
    if (cudaMemcpy(im.d_mask_emb, mask_row.data(), static_cast<size_t>(N) * sizeof(float),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        (void)cudaGetLastError();
        err = "MusaFastDflash2: failed uploading mask embedding";
        return false;
    }
    im.host_embed_fn = std::move(fn);
    im.bound_embed = true;
    return true;
}

bool MusaFastDflash2::bind_head(const void* head_w_dev, uint32_t head_type, int64_t head_rows, float head_scale,
                                std::string& err) {
    if (!impl_ || !impl_->loaded) {
        err = "MusaFastDflash2: load() must succeed before bind_head()";
        return false;
    }
    if (!head_w_dev || head_rows <= 0) {
        err = "MusaFastDflash2: invalid head_w_dev or head_rows";
        return false;
    }
    Impl& im = *impl_;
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

    const ImmaU4DenseMeta* u4 = imma_lookup_u4_dense(head_w_dev);
    if (u4 && u4->is_u3) {
        if (u4->n_in != im.cfg.hidden_size || u4->n_out != head_rows) {
            err = "MusaFastDflash2: U3 head shape mismatch";
            return false;
        }
        im.head_is_u3 = true;
        im.head_u4 = *u4;
    } else {
        if (head_type != 0u && head_type != 30u && !strata::kernels::native_mmvq_supported(static_cast<int>(head_type))) {
            err = "MusaFastDflash2: unsupported head GGUF type " + std::to_string(head_type);
            return false;
        }
        im.head_is_u3 = false;
        im.head_w = head_w_dev;
        im.head_type = head_type;
    }
    im.head_rows = head_rows;
    im.head_scale = head_scale;

    // Free previous logits buffer if any (tracked in owned_dev).
    if (im.logits) {
        for (size_t i = 0; i < im.owned_dev.size(); ++i) {
            if (im.owned_dev[i] == im.logits) {
                (void)cudaFree(im.logits);
                im.owned_dev[i] = nullptr;
                break;
            }
        }
        im.logits = nullptr;
    }
    const size_t lb = static_cast<size_t>(kMaxDrafts) * static_cast<size_t>(head_rows) * sizeof(float);
    void* lp = nullptr;
    if (!im.alloc_dev(lp, lb, err, "logits")) return false;
    im.logits = static_cast<float*>(lp);
    im.bound_head = true;
    return true;
}

bool MusaFastDflash2::context(const float* taps_dev, int64_t n, int64_t pos0, void* stream, std::string& err) {
    if (!impl_ || !impl_->loaded) {
        err = "MusaFastDflash2: not loaded";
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
    Impl& im = *impl_;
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
        err = std::string("MusaFastDflash2: context sync: ") + cudaGetErrorString(se);
        return false;
    }
    return true;
}

bool MusaFastDflash2::draft(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int ndraft,
                            int32_t* drafts, float* probs, void* stream, std::string& err) {
    if (!impl_ || !impl_->loaded) {
        err = "MusaFastDflash2: not loaded";
        return false;
    }
    Impl& im = *impl_;
    if (!im.bound_embed || !im.bound_head) {
        err = "MusaFastDflash2: bind_host_embed() and bind_head() required before draft()";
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
        im.host_embed_fn(anchor, im.h_anchor_emb);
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
    fast_df2_fill_embed_kernel<<<(N + 255) / 256, 256, 0, st>>>(im.d_anchor_emb, im.d_mask_emb, im.h, N, B);
    fast_df2_rope_table_kernel<<<B, 64, 0, st>>>(s_pos, B, im.d_rope_inv, im.rt_blk);

    ImmaCompactX cx{};
    auto quant = [&](const float* x, int n_in, int rows) -> bool {
        if (!imma_quant_compact_u8(x, nullptr, n_in, rows, im.scratch, im.scratch_bytes, st, &cx)) {
            err = "MusaFastDflash2: imma_quant_compact_u8 failed";
            return false;
        }
        return true;
    };
    auto linear = [&](const ImmaU8Meta& w, float* y) -> bool {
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

    fast_df2_rms_norm_kernel<<<B, 256, 0, st>>>(im.h, im.layers[0].input_norm, im.xn, N, eps);
    if (!chk_launch("rms_norm l0")) return false;

    const int q_groups = (im.cfg.num_heads / im.cfg.num_kv_heads) / 4;
    for (int l = 0; l < L; ++l) {
        const auto& W = im.layers[static_cast<size_t>(l)];
        if (!quant(im.xn, N, B)) return false;
        if (!linear(W.attn_conv_proj, im.dyn)) return false;
        fast_df2_conv_prepare_kernel<<<dim3(N / 256, B), 256, 0, st>>>(im.xn, im.dyn, dyn_stride, W.attn_conv_base,
                                                                       im.xc, N, G);
        if (!quant(im.xc, N, B)) return false;
        if (!linear(W.qkv_proj, im.qkv)) return false;
        fast_df2_norm_rope_qkv_split_kernel<<<dim3(B, im.cfg.num_heads + 2 * im.cfg.num_kv_heads), 128, 0, st>>>(
            im.qkv, W.q_norm, W.k_norm, im.rt_blk, im.qn, im.kblk, im.v,
            im.cfg.num_heads, im.cfg.num_kv_heads, eps);
        fast_df2_gqa_attn_0spill_kernel<<<dim3(B, im.cfg.num_kv_heads, q_groups), 128, 0, st>>>(
            im.qn, im.kring[l], im.vring[l], im.kblk, im.v, im.tag, im.ao, s_pos, epoch_i, kRing, win,
            im.cfg.num_heads, im.cfg.num_kv_heads, B, causal);
        if (!chk_launch("attn")) return false;
        if (!quant(im.ao, HQ, B)) return false;
        if (!linear(W.o_proj, im.o)) return false;
        fast_df2_conv_res_rms_kernel<<<B, 256, 0, st>>>(im.o, im.dyn, dyn_stride, W.attn_conv_base + 2 * N, im.h,
                                                        W.post_attn_norm, im.xn, N, G, eps);
        if (!quant(im.xn, N, B)) return false;
        if (!linear(W.mlp_conv_proj, im.dyn)) return false;
        fast_df2_conv_prepare_kernel<<<dim3(N / 256, B), 256, 0, st>>>(im.xn, im.dyn, dyn_stride, W.mlp_conv_base,
                                                                       im.xc, N, G);
        if (!quant(im.xc, N, B)) return false;
        if (!linear(W.gu_proj, im.gu)) return false;
        fast_df2_swiglu_fused_kernel<<<dim3((I + 255) / 256, B), 256, 0, st>>>(im.gu, im.swi, I, B);
        if (!quant(im.swi, I, B)) return false;
        if (!linear(W.down_proj, im.mlp)) return false;
        const float* next_gamma = (l + 1 < L) ? im.layers[static_cast<size_t>(l + 1)].input_norm : im.final_norm;
        float* next_out = (l + 1 < L) ? im.xn : im.fn;
        fast_df2_conv_res_rms_kernel<<<B, 256, 0, st>>>(im.mlp, im.dyn, dyn_stride, W.mlp_conv_base + 2 * N, im.h,
                                                        next_gamma, next_out, N, G, eps);
        if (!chk_launch("layer conv_res_rms")) return false;
    }

    const float* mask_rows = im.fn + N;
    const int nd = ndraft;
    if (im.head_is_u3) {
        if (!imma_u4_dense_decode(im.head_u4, mask_rows, im.logits, nd, st, im.scratch, im.scratch_bytes, nullptr,
                                  im.head_scale)) {
            err = "MusaFastDflash2: U3 lm_head decode failed";
            return false;
        }
    } else if (im.head_type == 0u || im.head_type == 30u) {
        const int is_bf16 = (im.head_type == 30u) ? 1 : 0;
        fast_df2_head_f32_bf16_kernel<<<dim3(static_cast<unsigned>(im.head_rows), static_cast<unsigned>(nd)), 256, 0, st>>>(
            static_cast<const uint8_t*>(im.head_w), is_bf16, mask_rows, im.logits, N, static_cast<int>(im.head_rows),
            nd, im.head_scale);
        if (!chk_launch("head f32/bf16")) return false;
    } else {
        strata::kernels::native_quantize_q8_1(mask_rows, im.xq_head, N, nd, st);
        strata::kernels::native_mmvq(static_cast<int>(im.head_type), im.head_w, im.xq_head, im.logits, N,
                                     static_cast<int>(im.head_rows), nd, st);
        if (!chk_launch("native_mmvq head")) return false;
        if (im.head_scale != 1.0f) {
            const size_t cnt = static_cast<size_t>(nd) * static_cast<size_t>(im.head_rows);
            const unsigned blocks = static_cast<unsigned>((cnt + 255u) / 256u);
            fast_df2_scale_inplace_kernel<<<blocks, 256, 0, st>>>(im.logits, im.head_scale, cnt);
        }
    }
    if (!quant(mask_rows, N, nd)) return false;
    if (!linear(im.sel_proj_w, im.hsel)) return false;

    const int64_t n_vocab = im.head_rows;
    float* cval = reinterpret_cast<float*>(im.top_scratch);
    int32_t* cidx = reinterpret_cast<int32_t*>(cval + static_cast<size_t>(kMaxDrafts) *
                                                         static_cast<size_t>(kFastDf2TopCands));
    fast_df2_topk16_part_kernel<<<dim3(nd, kFastDf2TopBlocks), kFastDf2TopPartThreads, 0, st>>>(im.logits, n_vocab,
                                                                                                 cval, cidx);
    fast_df2_topk16_merge_kernel<<<nd, 256, 0, st>>>(cval, cidx, im.topval, im.toptok);
    fast_df2_select_kernel<<<1, 256, 0, st>>>(im.hsel, im.topval, im.toptok, im.pred_cb, im.succ_cb, 256, nd,
                                              im.cfg.vocab_size, im.cfg.output_multiplier, im.cfg.logit_softcap,
                                              anchor, im.out_tok, im.out_prob);
    if (!chk_launch("select")) return false;

    const cudaError_t se = cudaStreamSynchronize(st);
    if (se != cudaSuccess) {
        err = std::string("MusaFastDflash2: draft sync: ") + cudaGetErrorString(se);
        return false;
    }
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

void MusaFastDflash2::reset() {
    if (!impl_ || !impl_->loaded) return;
    Impl& im = *impl_;
    ++im.epoch;
    if (im.epoch == 0) {
        int prev_dev = 0;
        const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        if (cudaSetDevice(im.device) == cudaSuccess) {
            if (im.tag) {
                (void)cudaMemsetAsync(im.tag, 0xff, static_cast<size_t>(kRing) * sizeof(int64_t), im.cs);
                (void)cudaStreamSynchronize(im.cs);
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

size_t MusaFastDflash2::vram_bytes() const noexcept { return impl_ ? impl_->vram : 0; }

} // namespace herd::grouped_moe

#endif // defined(__MUSA_BUILD__)

#endif // HERD_MUSA_FAST_DFLASH2_HIP
