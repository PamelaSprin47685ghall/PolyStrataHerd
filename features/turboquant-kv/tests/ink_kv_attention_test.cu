#include "ink_kv_attention.hpp"
#include <cuda_runtime.h>
#include <saw4_gpu.hpp>
#include <turbo3_gpu.hpp>
#include <turbo4_gpu.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cstring>
#include <vector>

static void check(bool ok, const char* message) { if (!ok) { std::fprintf(stderr, "%s\n", message); std::exit(1); } }
struct Device {
    float* p = nullptr;
    explicit Device(const std::vector<float>& src) { check(cudaMalloc(&p, src.size() * sizeof(float)) == cudaSuccess, "allocate"); check(cudaMemcpy(p, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "upload"); }
    ~Device() { cudaFree(p); }
};
int main() {
    constexpr int heads = 4, kv = 2, dim = 128, nr = 16, extent = 5, cap = 7, rows = 2, first = 5;
    auto make = [](int n, float phase) { std::vector<float> x(n); for (int i = 0; i < n; ++i) x[i] = std::sin(i * 0.073f + phase); return x; };
    auto q = make(rows * heads * dim, .2f), r = make(rows * heads * nr, .8f);
    auto bias = make(extent * nr, .4f), sink = make(rows * heads, .1f), gate = make(rows * heads * dim, .7f);
    auto k = make(cap * kv * dim, .5f), v = make(cap * kv * dim, 1.5f);
    std::vector<float> output(q.size());
    Device dq(q), dr(r), db(bias), ds(sink), dg(gate), dk(k), dv(v), dout(output);
    herd::ink_kv::Attention a{dq.p, dr.p, db.p, ds.p, dg.p, dk.p, dv.p, dout.p,
                               first, rows, heads, kv, dim, nr, extent, cap, 4, 0};
    check(herd::ink_kv::attend_decoded(a, nullptr), "launch");
    check(cudaMemcpy(output.data(), dout.p, output.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "download");
    for (int t = 0; t < rows; ++t) for (int h = 0; h < heads; ++h) {
        const int pos = first + t, kh = h / (heads / kv), lo = std::max(0, pos - a.window + 1);
        std::vector<double> scores(pos - lo + 1);
        double peak = sink[t * heads + h];
        for (int j = lo; j <= pos; ++j) {
            double s = 0.;
            for (int d = 0; d < dim; ++d) s += double(q[(t * heads + h) * dim + d]) * k[(j * kv + kh) * dim + d] / std::sqrt(double(dim));
            const int dist = pos - j;
            if (dist < extent) for (int d = 0; d < nr; ++d) s += double(r[(t * heads + h) * nr + d]) * bias[dist * nr + d];
            scores[j - lo] = s; peak = std::max(peak, s);
        }
        double denom = std::exp(double(sink[t * heads + h]) - peak);
        for (double s : scores) denom += std::exp(s - peak);
        for (int d = 0; d < dim; ++d) {
            double sum = 0.;
            for (int j = lo; j <= pos; ++j) sum += std::exp(scores[j - lo] - peak) * v[(j * kv + kh) * dim + d];
            const auto idx = (t * heads + h) * dim + d;
            const double expected = sum / denom / (1. + std::exp(-double(gate[idx])));
            check(std::abs(output[idx] - expected) < 2e-5, "Inkling bias/sink/gate mismatch");
        }
    }
    // Compare each compressed format with the same stored keys and values
    // reconstructed by its codec, including the recorded device positions.
    std::vector<float> expected(output.size());
    Device rk(k), rv(v), ckbuf(k), cvbuf(v), scratch(k), pos(std::vector<float>(8));
    Device decoded_k(k), decoded_v(v);
    const long long positions[]{first,91,first+1,19};
    check(cudaMemcpy(pos.p,positions,sizeof(positions),cudaMemcpyHostToDevice)==cudaSuccess,"recorded positions");
    a.keys=rk.p; a.values=rv.p; a.window=0;
    for (int layout=1;layout<=3;++layout) {
        constexpr int width=kv*dim;
        if (layout==3) {
            auto* p=reinterpret_cast<unsigned char*>(scratch.p);
            auto* ks=reinterpret_cast<uint16_t*>(p+cap*width);
            auto* vs=ks+cap*kv;
            herd::saw4::store_key(dk.p,p,ks,width,0,cap,nullptr,nullptr);
            herd::saw4::store_value(dv.p,p+cap*width/2,vs,width,0,cap,nullptr,nullptr);
            herd::ink_kv::scatter_saw(p,ks,p+cap*width/2,vs,ckbuf.p,cvbuf.p,width,0,cap,nullptr,nullptr);
            herd::saw4::gather_key(p,ks,rk.p,width,0,cap,nullptr);
            herd::saw4::gather_value(p+cap*width/2,vs,rv.p,width,0,cap,nullptr);
        } else {
            herd::turbo3::store(dv.p,cvbuf.p,width,0,cap,nullptr,0,nullptr);
            herd::turbo3::gather(cvbuf.p,rv.p,width,0,cap,nullptr);
            if (layout==2) {
                herd::turbo4::store_key(dk.p,ckbuf.p,width,0,cap,nullptr,nullptr);
                herd::turbo4::gather(ckbuf.p,rk.p,width,0,cap,nullptr);
            } else {
                herd::turbo3::store_key(dk.p,ckbuf.p,width,0,cap,nullptr,0,nullptr);
                std::vector<unsigned char> packed(cap*(width+width/16));
                check(cudaMemcpy(packed.data(),ckbuf.p,packed.size(),cudaMemcpyDeviceToHost)==cudaSuccess,"read Q8 keys");
                std::vector<float> decoded(k.size());
                for (int j=0;j<cap;++j) for (int i=0;i<width;++i) {
                    const auto* row=packed.data()+j*(width+width/16);
                    __half scale;
                    std::memcpy(&scale,row+width+2*(i/32),2);
                    decoded[j*width+i]=int8_t(row[i])*__half2float(scale);
                }
                check(cudaMemcpy(rk.p,decoded.data(),decoded.size()*sizeof(float),cudaMemcpyHostToDevice)==cudaSuccess,"upload Q8 reference");
            }
        }
        check(herd::ink_kv::attend_decoded(a,nullptr),"launch decoded codec reference");
        check(cudaMemcpy(expected.data(),dout.p,expected.size()*sizeof(float),cudaMemcpyDeviceToHost)==cudaSuccess,"read reference");
        auto decoded=a;
        decoded.keys=decoded_k.p; decoded.values=decoded_v.p;
        check(herd::ink_kv::decode_fp32(ckbuf.p,cvbuf.p,decoded_k.p,decoded_v.p,kv,0,first,layout,nullptr),
              "decode committed prefix");
        check(herd::ink_kv::decode_fp32(ckbuf.p,cvbuf.p,decoded_k.p,decoded_v.p,kv,first,rows,layout,nullptr),
              "decode suffix into absolute rows");
        check(herd::ink_kv::attend_decoded(decoded,nullptr),"attend through explicit FP32 view");
        check(cudaMemcpy(output.data(),dout.p,output.size()*sizeof(float),cudaMemcpyDeviceToHost)==cudaSuccess,"read FP32 view");
        for (size_t i=0;i<output.size();++i)
            check(std::abs(output[i]-expected[i])<2e-5,"explicit FP32 view changed decoded math");
        auto recorded=a; recorded.first_position=0;
        check(herd::ink_kv::attend_compressed(recorded,ckbuf.p,cvbuf.p,layout,
              reinterpret_cast<const long long*>(pos.p),nullptr),"launch compressed codec");
        check(cudaMemcpy(output.data(),dout.p,output.size()*sizeof(float),cudaMemcpyDeviceToHost)==cudaSuccess,"read compressed");
        for (size_t i=0;i<output.size();++i)
            check(std::abs(output[i]-expected[i])<2e-5,"compressed attention changed decoded math");
    }
    a.window=4;
    a.dim = 64;
    check(!herd::ink_kv::attend_decoded(a, nullptr), "unsupported dimension must fail closed");
    a.dim = dim; a.ring = cap;
    check(!herd::ink_kv::attend_decoded(a, nullptr), "multirow ring must fail closed");
    std::puts("PASS: Inkling decoded attention relative bias, sink, gate, causal window");
}
