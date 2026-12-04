#pragma once
#include "bfla_ink_gpu.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
inline void check(bool ok, const char* text) { if (!ok) { std::fprintf(stderr,"%s\n",text); std::exit(1); } }
#define CHECK(x) check(bool(x), #x)
template<class T> struct Device {
    T* p{};
    explicit Device(size_t n) { CHECK(cudaMalloc(&p, n*sizeof(T)) == cudaSuccess); }
    ~Device() { cudaFree(p); }
    void put(const std::vector<T>& v) { CHECK(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice)==cudaSuccess); }
    T first() { T x; CHECK(cudaMemcpy(&x,p,sizeof(T),cudaMemcpyDeviceToHost)==cudaSuccess); return x; }
};
struct Fixture {
    static constexpr int n=130, D=128;
    Device<float> q{D}, r{1}, bias{n}, sink{1}, gate{D}, k{n*D}, v{n*D}, out{D};
    Device<herd::kv::Range> images{3};
    std::vector<float> bk=std::vector<float>(n*D), bv=bk, br=std::vector<float>(n,-8.f);
    cudaStream_t stream{};
    herd::bfla_ink::Attention a{q.p,r.p,bias.p,sink.p,gate.p,k.p,v.p,out.p,images.p,3,n-2,1,1,1,D,1,n,n};
    herd::bfla_ink::Visit visit{{1,1,0},2,{1,1,n-1},{1}};
    Fixture() {
        CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)==cudaSuccess);
        std::vector<float> query(D); query[0]=1.75f; query[1]=-0.5f;
        q.put(query); r.put({1.25f}); sink.put({0.7f}); gate.put(std::vector<float>(D,-0.4f));
        images.put({{70,1},{96,1},{129,1}});
        for(int i=0;i<n;++i) {
            bk[i*D]=0.13f*i; bk[i*D+1]=0.33f*i+1;
            bv[i*D]=0.03f*i-1;
        }
        br[119]=3.1f; br[58]=1.8f; br[32]=2.2f; br[1]=0.1f;
        k.put(bk); v.put(bv); bias.put(br);
    }
    ~Fixture(){cudaStreamDestroy(stream);}
    std::pair<double,double> oracle(bool sparse, int row = 0, bool changed = false) const {
        double den=std::exp(0.7), total=den, value=0;
        for(int i=0;i<=a.first_position+row;++i) {
            double w=std::exp((1.75*bk[i*D]-0.5*bk[i*D+1])/std::sqrt(128.)+1.25*br[a.first_position+row-i]);
            total+=w;
            if(!sparse || i<16 || i==(changed ? 71 : 70) || i==96 || i>=128) { den+=w; value+=w*bv[i*D]; }
        }
        return {value/den/(1+std::exp(0.4)),den/total};
    }
    void sync(){CHECK(cudaStreamSynchronize(stream)==cudaSuccess);}
};
