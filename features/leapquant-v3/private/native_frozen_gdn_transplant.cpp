// Private separately built proof of detached full-precision p19 import.
// Never opens a model, Engine, live state, or graph.
#include <hip/hip_runtime_api.h>
#include "strata/poly/kernels.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

// Stable OpenSSL SHA256 one-shot ABI. The standalone build links libcrypto.so.3
// by exact SONAME; no dynamically selected algorithm or pathname hashing.
extern "C" unsigned char* SHA256(const unsigned char*, std::size_t, unsigned char*);

namespace {
constexpr int C=8192,V=4096,H=32,K=16,D=128,N=57,Start=19;
constexpr std::size_t P=C*3,M=H*D*D,Pair=P+M,Values=2*Pair+(N-Start)*V;
constexpr std::size_t Total=737024, Retained=3*Pair+2*N*V, P19=Pair+N*V;
constexpr std::array<std::size_t,8> Lengths{N*C,N*V,N*H,N*H,C*4,H,H,D};
constexpr std::string_view PackPin="fbcd877805e3a13d76069a639e7d75cec9da68996ab3ebe1b7a0deecc5252199";
constexpr std::string_view RetainedPin="628cc49a3d1e2144446d8fdb58b7b2e3e1a1839845e3a9a124847bd18ba25bf8";
constexpr std::string_view PastPin="975822f125751fae84847dd595008aba69fc889695fb399511525089d4612ab5";
constexpr std::string_view MatrixPin="c4deb96e7ab3ac23bfd3f911bf5a09124a3ae21e8b0dadd26a2f83f7cba3208a";
constexpr float Eps=std::bit_cast<float>(std::uint32_t{0x358637bd});
static_assert(std::endian::native==std::endian::little && sizeof(float)==4);
static_assert(Total==N*(C+V+2*H)+C*4+2*H+D && Values==1253376 && P19+Pair<Retained);

constexpr std::size_t bytes(std::size_t n) {return n*sizeof(float);}
void ck(hipError_t e,const char* op) {
    if(e!=hipSuccess) throw std::runtime_error(std::string(op)+": "+hipGetErrorString(e));
}
struct Fd {
    const int id;
    ~Fd(){if(id>=0) (void)::close(id);}
};
bool same(const struct stat& a,const struct stat& b) {
    return a.st_dev==b.st_dev && a.st_ino==b.st_ino && a.st_mode==b.st_mode &&
           a.st_nlink==b.st_nlink && a.st_size==b.st_size &&
           a.st_ctim.tv_sec==b.st_ctim.tv_sec && a.st_ctim.tv_nsec==b.st_ctim.tv_nsec &&
           a.st_mtim.tv_sec==b.st_mtim.tv_sec && a.st_mtim.tv_nsec==b.st_mtim.tv_nsec;
}
std::string sha(const float* p,std::size_t n) {
    std::array<unsigned char,32> digest{};
    if(!SHA256(reinterpret_cast<const unsigned char*>(p),bytes(n),digest.data()))
        throw std::runtime_error("SHA256 failed");
    std::string h;
    for(unsigned char x:digest) {
        h+="0123456789abcdef"[x>>4];
        h+="0123456789abcdef"[x&15];
    }
    return h;
}
void finite(const float* p,std::size_t n) {
    if(!std::all_of(p,p+n,[](float v){return std::isfinite(v);}))
        throw std::invalid_argument("nonfinite transplant artifact");
}
std::vector<float> load(const char* path,std::size_t n,std::string_view pin) {
    const Fd f{::open(path,O_RDONLY|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC)};
    struct stat a{},b{};
    if(f.id<0 || ::fstat(f.id,&a) || !S_ISREG(a.st_mode) || a.st_nlink!=1 ||
       a.st_size!=static_cast<off_t>(bytes(n)))
        throw std::invalid_argument("expected pinned regular artifact with exact extent");
    std::vector<float> x(n);
    auto* p=reinterpret_cast<char*>(x.data());
    auto left=bytes(n);
    while(left) {
        const auto got=::read(f.id,p,left);
        if(got<0 && errno==EINTR) continue;
        if(got<=0) throw std::runtime_error("short transplant input");
        p+=got;left-=static_cast<std::size_t>(got);
    }
    if(::fstat(f.id,&b) || !same(a,b) || sha(x.data(),n)!=pin)
        throw std::invalid_argument("transplant input changed or wrong independent SHA256");
    finite(x.data(),n);
    return x;
}

void causal(const float* past,const std::vector<float>& in,int end) {
    for(int ch=0;ch<C;++ch)
        for(int t=0;t<3;++t)
            if(std::bit_cast<std::uint32_t>(past[ch*3+t])!=
               std::bit_cast<std::uint32_t>(in[(end-3+t)*C+ch]))
                throw std::runtime_error("noncausal B.past byte");
}
struct Stream {
    hipStream_t id{};
    Stream(){ck(hipStreamCreateWithFlags(&id,hipStreamNonBlocking),"private stream");}
    ~Stream(){(void)hipStreamDestroy(id);}
    Stream(const Stream&)=delete;
};
struct Event {
    hipEvent_t id{};
    Event(){ck(hipEventCreateWithFlags(&id,hipEventDisableTiming),"private event");}
    ~Event(){(void)hipEventDestroy(id);}
    Event(const Event&)=delete;
    void retire(hipStream_t stream,const char* phase) const {
        ck(hipEventRecord(id,stream),phase);
        ck(hipEventSynchronize(id),phase);
        ck(hipStreamSynchronize(stream),phase);
    }
};
struct Dev {
    float* p{};
    std::size_t n;
    explicit Dev(std::size_t count):n(count) {
        ck(hipMalloc(reinterpret_cast<void**>(&p),bytes(n)),"private device allocation");
    }
    ~Dev(){(void)hipFree(p);}
    Dev(const Dev&)=delete;
};
struct Host {
    float* p{};
    explicit Host(std::size_t n){ck(hipHostMalloc(reinterpret_cast<void**>(&p),bytes(n)),"pinned host allocation");}
    ~Host(){(void)hipHostFree(p);}
    Host(const Host&)=delete;
};
struct Span {const void* p;std::size_t n;};
template<std::size_t S> void exclusive(const std::array<Span,S>& spans) {
    for(std::size_t a=0;a<S;++a) {
        const auto lo=reinterpret_cast<std::uintptr_t>(spans[a].p);
        const auto len=bytes(spans[a].n);
        if(!lo || !len || UINTPTR_MAX-lo<len) throw std::runtime_error("invalid buffer extent");
        const auto hi=lo+len;
        for(std::size_t b=0;b<a;++b) {
            const auto other=reinterpret_cast<std::uintptr_t>(spans[b].p);
            if(lo<other+bytes(spans[b].n) && other<hi) throw std::runtime_error("aliased buffer pair");
        }
    }
}
void checked_device() {
    int count=0;
    ck(hipGetDeviceCount(&count),"visible device count");
    if(count!=1) throw std::runtime_error("expect exactly one visible trusted HIP device");
    ck(hipSetDevice(0),"select private device");
    std::array<char,64> pci{};
    ck(hipDeviceGetPCIBusId(pci.data(),static_cast<int>(pci.size()),0),"PCI identity");
    if(pci.back()!=0 || std::string_view(pci.data())!="0000:07:00.0")
        throw std::runtime_error("unexpected device PCI identity");
}
std::vector<float> transplant(const std::vector<float>& in,const float* start) {
    checked_device();
    Stream st;
    Event poison_done,import_done,terminal_done;
    Dev p(P),m(M),proj(N*C),z(N*V),ar(N*H),br(N*H),c(C*4),dt(H),a(H),norm(D);
    const int n=N-Start;
    Dev qkv(n*C),alpha(n*H),beta(n*H),gated(n*V);
    Host source(Pair),poison(Pair),imported(Pair),terminal(Pair+n*V);
    std::vector<float> out;
    out.reserve(Values);
    exclusive(std::array<Span,4>{{{source.p,Pair},{poison.p,Pair},{imported.p,Pair},{terminal.p,Pair+n*V}}});
    exclusive(std::array<Span,14>{{{p.p,P},{m.p,M},{proj.p,proj.n},{z.p,z.n},{ar.p,ar.n},{br.p,br.n},
        {c.p,c.n},{dt.p,dt.n},{a.p,a.n},{norm.p,norm.n},{qkv.p,qkv.n},{alpha.p,alpha.n},
        {beta.p,beta.n},{gated.p,gated.n}}});
    if(poison_done.id==import_done.id || poison_done.id==terminal_done.id || import_done.id==terminal_done.id)
        throw std::runtime_error("aliased event identity");
    std::memcpy(source.p,start,bytes(Pair));
    // Seed the actual D2H destinations differently, so a missing D2H cannot
    // accidentally let uninitialized or stale host bytes satisfy validation.
    std::memset(poison.p,0,bytes(Pair));
    std::memset(imported.p,0xff,bytes(Pair));
    std::memset(terminal.p,0xff,bytes(Pair+n*V));
    const auto upload=[&](float* dst,const float* src,std::size_t nvals,const char* op) {
        ck(hipMemcpyAsync(dst,src,bytes(nvals),hipMemcpyHostToDevice,st.id),op);
    };
    const auto read=[&](float* dst,const Dev& src,const char* op) {
        ck(hipMemcpyAsync(dst,src.p,bytes(src.n),hipMemcpyDeviceToHost,st.id),op);
    };
    try {
        float* targets[]={proj.p,z.p,ar.p,br.p,c.p,dt.p,a.p,norm.p};
        std::size_t offset=0;
        for(std::size_t i=0;i<Lengths.size();++i) {
            ck(hipMemcpy(targets[i],in.data()+offset,bytes(Lengths[i]),hipMemcpyHostToDevice),"upload frozen input");
            offset+=Lengths[i];
        }
        // Prove fresh device state carried a different known byte pattern,
        // before requesting either import. No scratch/source buffer aliases it.
        ck(hipMemsetAsync(p.p,0xff,bytes(P),st.id),"poison B.past");
        ck(hipMemsetAsync(m.p,0xff,bytes(M),st.id),"poison B.s");
        read(poison.p,p,"read poisoned B.past");
        read(poison.p+P,m,"read poisoned B.s");
        poison_done.retire(st.id,"retire poison event");
        const auto* poison_bytes=reinterpret_cast<const unsigned char*>(poison.p);
        if(!std::all_of(poison_bytes,poison_bytes+bytes(Pair),[](unsigned char x){return x==0xff;}))
            throw std::runtime_error("fresh pair did not contain expected poison");
        upload(p.p,source.p,P,"import B.past");
        upload(m.p,source.p+P,M,"import B.s");
        read(imported.p,p,"read distinct imported B.past");
        read(imported.p+P,m,"read distinct imported B.s");
        import_done.retire(st.id,"retire both exact import readbacks");
        if(std::memcmp(imported.p,start,bytes(Pair)) || std::memcmp(source.p,start,bytes(Pair)))
            throw std::runtime_error("fresh imported-start plane or immutable source mismatch");
        out.insert(out.end(),imported.p,imported.p+Pair);
        // No recurrence enqueue before the separate import event retires.
        ck(hipMemcpyAsync(alpha.p,ar.p+Start*H,bytes(n*H),hipMemcpyDeviceToDevice,st.id),"fresh alpha gate");
        ck(hipMemcpyAsync(beta.p,br.p+Start*H,bytes(n*H),hipMemcpyDeviceToDevice,st.id),"fresh beta gate");
        strata::poly::conv4_silu(proj.p+Start*C,p.p,c.p,qkv.p,C,n,st.id,nullptr,0,0);
        ck(hipGetLastError(),"stock conv4 launch");
        strata::poly::gdn_step(qkv.p,alpha.p,beta.p,dt.p,a.p,m.p,z.p+Start*V,norm.p,
                                gated.p,D,H,K,n,Eps,st.id,nullptr,0,0);
        ck(hipGetLastError(),"stock gdn launch");
        read(terminal.p,p,"read p57 B.past");
        read(terminal.p+P,m,"read p57 B.s");
        read(terminal.p+Pair,gated,"read [19,57) post-RMS/SiLU pre-W_o");
        terminal_done.retire(st.id,"retire continuation event");
        finite(terminal.p,Pair+n*V);
        causal(terminal.p,in,N);
        if(std::memcmp(source.p,start,bytes(Pair))) throw std::runtime_error("immutable p19 source changed");
        out.insert(out.end(),terminal.p,terminal.p+Pair+n*V);
    } catch(...) {
        // Do not run pinned/device destructors past an unproven drain. A
        // process-scoped context owns this private stream and all its memory.
        if(hipStreamSynchronize(st.id)!=hipSuccess) {
            std::fputs("Leap transplant: stream retirement unknown; no evidence published\n",stderr);
            std::_Exit(3);
        }
        throw;
    }
    return out;
}
void save(const char* file,const std::vector<float>& x) {
    if(x.size()!=Values) throw std::logic_error("transplant output extent mismatch");
    const Fd f{::open(file,O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600)};
    if(f.id<0) throw std::runtime_error("fresh private output required");
    const auto* p=reinterpret_cast<const char*>(x.data());
    auto left=bytes(x.size());
    while(left) {
        const auto n=::write(f.id,p,left);
        if(n<0 && errno==EINTR) continue;
        if(n<=0) throw std::runtime_error("short output; nonzero exit, reject artifact");
        p+=n;left-=static_cast<std::size_t>(n);
    }
    if(::fsync(f.id)) throw std::runtime_error("output fsync failed; reject artifact");
}
}
int main(int argc,char** argv) {
    try {
        const bool pre=argc==5 && std::string_view(argv[1])=="--preflight";
        const bool run=argc==6 && std::string_view(argv[1])=="--standalone-stock-gdn-transplant";
        if((!pre && !run) || std::string_view(argv[2])!="358637bd")
            throw std::invalid_argument("usage: {--preflight|--standalone-stock-gdn-transplant} 358637bd FROZEN_PACK RETAINED_OUTPUT [FRESH_OUTPUT]");
        if(run) {
            struct stat old{};
            if(::lstat(argv[5],&old)==0 || errno!=ENOENT)
                throw std::invalid_argument("transplant output is not fresh");
        }
        const auto in=load(argv[3],Total,PackPin);
        const auto retained=load(argv[4],Retained,RetainedPin);
        const auto* start=retained.data()+P19;
        if(sha(start,P)!=PastPin || sha(start+P,M)!=MatrixPin)
            throw std::invalid_argument("wrong p19 input planes");
        causal(start,in,Start);
        if(pre) {
            std::puts("LEAP_STOCK_GDN_TRANSPLANT_PREFLIGHT_OK input_pins=4 phase=host_before_hip");
            return 0;
        }
        const auto out=transplant(in,start);
        save(argv[5],out);
        if(std::printf("LEAP_STOCK_GDN_TRANSPLANT_DONE pci=0000:07:00.0 range=19:57 observable=post-rms-silu-gate-pre-wo poison=verified imported=readback-exact state=disjoint events=3 values=%zu\n",
                       out.size())<0 || std::fflush(stdout))
            throw std::runtime_error("transplant completion receipt write failed");
        return 0;
    } catch(const std::exception& e) {
        std::fprintf(stderr,"Leap transplant: %s\n",e.what());
        return 2;
    }
}
