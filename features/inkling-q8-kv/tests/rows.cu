#include "rows.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
using namespace strata::poly;
constexpr int dim=128, nkv=2, heads=6, rel=16, width=nkv*dim, room=2048, window=1024, ring=1152;
constexpr int row_bytes=width+width/16, extent=37;
void check(cudaError_t rv) { if(rv!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rv)); }
void require(bool ok,const char* why) { if(!ok) throw std::runtime_error(why); }
template<class T> struct Device {
    T* p;
    size_t n;
    explicit Device(size_t n_) : n(n_) { check(cudaMalloc(&p,n*sizeof(T))); }
    ~Device() { cudaFree(p); }
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
    void upload(const T* x) { check(cudaMemcpy(p,x,n*sizeof(T),cudaMemcpyHostToDevice)); }
    std::vector<T> get() const {
        std::vector<T> r(n); check(cudaMemcpy(r.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost)); return r;
    }
};
// CPU Q8_0 packer: include positive/negative half ties and empty blocks.
void pack(const float* x,uint8_t* row) {
    for(int b=0;b<width;b+=32) {
        float m=0;
        for(int i=b;i<b+32;++i) m=std::max(m,std::abs(x[i]));
        const float delta=m/127.f, inv=delta ? 1.f/delta : 0.f;
        uint16_t half=__half_as_ushort(__float2half(delta));
        std::memcpy(row+width+b/16,&half,sizeof(half));
        for(int i=b;i<b+32;++i) row[i]=uint8_t(int8_t(std::round(x[i]*inv)));
    }
}
float unpack(const uint8_t* row,int d) {
    uint16_t half; std::memcpy(&half,row+width+(d/32)*2,sizeof(half));
    return int8_t(row[d])*__half2float(__ushort_as_half(half));
}
float wave(int x) { return std::sin(x*.13211f); }
int parts(int keys) { return (keys+255)/256; }  // 32 warps × 8 keys for 3 Q heads per KV head

void run(bool sliding,bool recorded) {
    const int capacity=sliding ? ring : room;
    std::array<long long,4> at{11,-99,1169,-99};
    Device<long long> positions(4); positions.upload(at.data());
    Device<float> q(2*heads*dim), r(2*heads*rel), g(2*heads*dim), bias(extent*rel), sink(2*heads), out(2*heads*dim);
    Device<float> weights(width*3), raw_k(2*width), raw_v(2*width), processed_k(2*width), processed_v(2*width);
    Device<float> ks0(2*width), ks1(2*width), vs0(2*width), vs1(2*width);
    Device<uint8_t> k0(capacity*row_bytes), k1(capacity*row_bytes), v0(capacity*row_bytes), v1(capacity*row_bytes);
    std::array<Device<uint8_t>*,2> keys{&k0,&k1},vals{&v0,&v1};
    std::array<std::vector<uint8_t>,2> hk,hv;
    std::vector<float> qh(q.n),rh(r.n),gh(g.n),bh(bias.n),sh(sink.n), rk(raw_k.n),rv(raw_v.n);
    for (size_t t=0;t<qh.size();++t) { qh[t]=wave(t)*.67f; gh[t]=wave(t+63)+wave(t+5); }
    for (size_t t=0;t<rh.size();++t) rh[t]=wave(t+72)*.32f;
    for (size_t t=0;t<bh.size();++t) bh[t]=wave(t+11)*.19f;
    for (size_t t=0;t<sh.size();++t) sh[t]=wave(t+15)*3.f;
    for(int i=0;i<2*width;++i) rv[i]=wave(i+19)*.57f;
    // Norm for 3 taps without dynamic weights is exactly .5.
    rk[0]=rk[width]=254; rk[1]=1; rk[2]=-1; rk[width+1]=-1; rk[width+2]=1;
    for(int slot=0;slot<2;++slot) {
        auto& pk=hk[slot]; auto& pv=hv[slot];
        pk.resize(capacity*row_bytes); pv.resize(capacity*row_bytes);
        std::array<float,width> x,y;
        for(int j=0;j<capacity;++j) {
            for(int d=0;d<width;++d) { x[d]=wave(j*7+d+slot*57)*.48f; y[d]=wave(j*13+d+slot*83)*.6f; }
            pack(x.data(),pk.data()+j*row_bytes); pack(y.data(),pv.data()+j*row_bytes);
        }
        keys[slot]->upload(pk.data()); vals[slot]->upload(pv.data());
    }
    q.upload(qh.data()); r.upload(rh.data()); g.upload(gh.data()); bias.upload(bh.data()); sink.upload(sh.data());
    raw_k.upload(rk.data()); raw_v.upload(rv.data());
    for(auto* d:{&weights,&ks0,&ks1,&vs0,&vs1}) check(cudaMemset(d->p,0,d->n*sizeof(float)));
    InkQkv w;
    w.q=q.p; w.r=r.p; w.kraw=raw_k.p; w.vraw=raw_v.p; w.kw=w.vw=weights.p;
    w.k=processed_k.p; w.v=processed_v.p; w.at=positions.p;
    w.n_head=heads; w.n_kv=nkv; w.dim=dim; w.n_rel=rel; w.taps=3; w.ring=sliding ? ring : 0;
    w.qk_thr=512; w.rel_thr=512; w.eps=1e-5f; w.kvq8=true;
    InkQkvRows wr;
    wr.kstate[0]=ks0.p; wr.kstate[1]=ks1.p; wr.vstate[0]=vs0.p; wr.vstate[1]=vs1.p;
    for(int i=0;i<2;++i) { wr.keys[i]=reinterpret_cast<uint16_t*>(keys[i]->p); wr.vals[i]=reinterpret_cast<uint16_t*>(vals[i]->p); }
    herd::inkling_q8::store_rows(w,wr,2,nullptr);
    const auto vk=processed_k.get(), vv=processed_v.get();
    auto state0=ks0.get(), state1=ks1.get();
    for(int i=0;i<width;++i) {
        require(state0[width+i]==rk[i] && state1[width+i]==rk[width+i] && vk[i]==.5f*rk[i] && vk[width+i]==.5f*rk[width+i],"row writer changed convolution ownership or order");
    }
    for(int s=0;s<2;++s) {
        const int p=int(at[2*s])%capacity;
        pack(vk.data()+s*width,hk[s].data()+p*row_bytes); pack(vv.data()+s*width,hv[s].data()+p*row_bytes);
        require(hk[s]==keys[s]->get() && hv[s]==vals[s]->get(),"Q8 row bytes/ties or writes outside current row");
        require(int8_t(hk[s][p*row_bytes+1])==(s?-1:1) && int8_t(hk[s][p*row_bytes+2])==(s?1:-1),"tie fixture is not effective");
    }
    InkAttn a;
    a.q=q.p; a.r=r.p; a.sink=sink.p; a.rel_bias=bias.p; a.gate=g.p; a.out=out.p; a.at=positions.p;
    a.room=recorded ? room : int(at[2])+1;
    a.rows=2; a.n_head=heads; a.n_kv=nkv; a.dim=dim; a.n_rel=rel; a.extent=extent;
    a.window=sliding ? window : 0; a.ring=sliding ? ring : 0; a.scale=1.f/std::sqrt(float(dim)); a.kvq8=true;
    InkAttnRows ar;
    for(int i=0;i<2;++i) {
        ar.keys[i]=wr.keys[i]; ar.vals[i]=wr.vals[i];
        const int own=recorded ? (i==0 ? 1024 : room) : int(at[2*i])+1;
        ar.parts[i]=parts(sliding ? std::min(window,own) : own);
    }
    const int nk=sliding?window:a.room;
    const size_t one=size_t(heads)*(nk+1+parts(nk)*dim);
    Device<float> scratch(2*one); a.score=scratch.p;
    for(int chunk : {2,1}) {
        a.score_n=chunk*one;
        herd::inkling_q8::attend_rows(a,ar,nullptr);
        const auto result=out.get();
        double max_abs=0;
        for(int s=0;s<2;++s) for(int h=0;h<heads;++h) {
            const int pos=int(at[2*s]), first=sliding?std::max(0,pos-window+1):0, off=(s*heads+h)*dim;
            const int qh0=(s*heads+h)*rel, base=h/3*dim;
            double sum=std::exp(double(sh[s*heads+h]));
            std::array<double,dim> acc{};
            for(int j=first;j<=pos;++j) {
                const auto* key=hk[s].data()+(j%capacity)*row_bytes;
                const auto* val=hv[s].data()+(j%capacity)*row_bytes;
                double d=0;
                for(int l=0;l<dim;++l) d+=double(qh[off+l])*unpack(key,base+l)*double(a.scale);
                if(pos-j<extent) for(int l=0;l<rel;++l) d+=double(rh[qh0+l])*bh[(pos-j)*rel+l];
                const double e=std::exp(d); sum+=e;
                for(int l=0;l<dim;++l) acc[l]+=e*unpack(val,base+l);
            }
            for(int l=0;l<dim;++l) {
                const auto want=acc[l]/sum/(1+std::exp(-double(gh[off+l])));
                const auto err=std::abs(result[off+l]-want);
                require(std::isfinite(err)&&err<2e-6,"FP64 oracle mismatch: Q8 attention, position or row scratch");
                max_abs=std::max(max_abs,err);
            }
        }
        std::printf("%s %s chunk=%d max_abs=%.8g\n",sliding?"rollover":"full",recorded?"recorded room":"eager room",chunk,max_abs);
    }
}
}
int main() {
    for(bool sliding:{false,true}) for(bool recorded:{false,true}) run(sliding,recorded);
}
