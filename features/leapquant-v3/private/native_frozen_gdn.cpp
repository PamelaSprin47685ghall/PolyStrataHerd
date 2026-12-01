// Independent explicit stock conv4/GDN replay, never opens a model or engine.
#include <hip/hip_runtime_api.h>
#include "strata/poly/kernels.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {
constexpr int C=8192,V=4096,H=32,K=16,D=128,N=57;
constexpr std::size_t P=C*3,M=H*D*D;
constexpr std::array<std::size_t,8> lengths{N*C,N*V,N*H,N*H,C*4,H,H,D};
constexpr std::size_t total=737024;
static_assert(std::endian::native==std::endian::little && sizeof(float)==4);
static_assert(total==N*(C+V+2*H)+C*4+2*H+D);

void ck(hipError_t e,const char* op) {
    if(e!=hipSuccess) throw std::runtime_error(std::string(op)+": "+hipGetErrorString(e));
}
struct Fd {
    int fd;
    ~Fd(){if(fd>=0) (void)::close(fd);}
};
bool same(const struct stat& a,const struct stat& b) {
    return a.st_dev==b.st_dev&&a.st_ino==b.st_ino&&a.st_mode==b.st_mode&&a.st_size==b.st_size&&
      a.st_ctim.tv_sec==b.st_ctim.tv_sec&&a.st_ctim.tv_nsec==b.st_ctim.tv_nsec&&
      a.st_mtim.tv_sec==b.st_mtim.tv_sec&&a.st_mtim.tv_nsec==b.st_mtim.tv_nsec;
}
std::vector<float> load(const char* file) {
    Fd f{::open(file,O_RDONLY|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC)};
    struct stat a{},b{};
    if(f.fd<0||::fstat(f.fd,&a)||!S_ISREG(a.st_mode)||a.st_size!=static_cast<off_t>(4*total))
        throw std::invalid_argument("expected exact regular frozen f32 pack");
    std::vector<float> x(total);
    auto* p=reinterpret_cast<char*>(x.data());
    std::size_t left=x.size()*sizeof(float);
    while(left) {
        const auto n=::read(f.fd,p,left);
        if(n<0&&errno==EINTR) continue;
        if(n<=0) throw std::runtime_error("short frozen input");
        const auto count=static_cast<std::size_t>(n);
        p+=count;left-=count;
    }
    if(::fstat(f.fd,&b)||!same(a,b)||
       !std::all_of(x.begin(),x.end(),[](float v){return std::isfinite(v);}))
        throw std::invalid_argument("changed or nonfinite frozen pack");
    return x;
}
struct Stream {
    hipStream_t p{};
    Stream(){ck(hipStreamCreateWithFlags(&p,hipStreamNonBlocking),"create private stream");}
    ~Stream(){(void)hipStreamSynchronize(p); (void)hipStreamDestroy(p);}
};
struct Event {
    hipEvent_t p{};
    Event(){ck(hipEventCreateWithFlags(&p,hipEventDisableTiming),"create private event");}
    ~Event(){(void)hipEventDestroy(p);}
};
struct Dev {
    float* p{};
    explicit Dev(std::size_t n){ck(hipMalloc(reinterpret_cast<void**>(&p),n*4),"private device memory");}
    ~Dev(){(void)hipFree(p);}
    Dev(const Dev&)=delete;
    Dev& operator=(const Dev&)=delete;
};
struct State {
    Dev p{P},m{M};
    void cold(hipStream_t s) {
        ck(hipMemsetAsync(p.p,0,4*P,s),"cold B.past");
        ck(hipMemsetAsync(m.p,0,4*M,s),"cold B.s");
    }
};
struct Host {
    float* p{};
    explicit Host(std::size_t n){ck(hipHostMalloc(reinterpret_cast<void**>(&p),4*n),"private output staging");}
    ~Host(){(void)hipHostFree(p);}
};

std::vector<float> replay(const std::vector<float>& in,float eps,int device) {
    ck(hipSetDevice(device),"explicit private device");
    Stream st;
    State whole,split;
    Dev proj(N*C),z(N*V),ar(N*H),br(N*H),c(C*4),dt(H),a(H),norm(D);
    Dev qkv(N*C),alpha(N*H),beta(N*H),gated(N*V);
    Host host(P+M+N*V);
    std::vector<float> output;
    output.reserve(3*(P+M)+2*N*V);
    try {
        float* targets[]={proj.p,z.p,ar.p,br.p,c.p,dt.p,a.p,norm.p};
        std::size_t offset=0;
        for(std::size_t i=0;i<lengths.size();++i) {
            // input remains immutable; this synchronous upload does not expose
            // lifetimes of the original model or of caller-owned device memory.
            ck(hipMemcpy(targets[i],in.data()+offset,4*lengths[i],hipMemcpyHostToDevice),"upload frozen input");
            offset+=lengths[i];
        }
        whole.cold(st.p);split.cold(st.p);
        auto call=[&](State& state,int low,int high) {
            const int n=high-low;
            auto copy_gate=[&](float* dest,const float* src){
                ck(hipMemcpyAsync(dest,src+low*H,n*H*4,hipMemcpyDeviceToDevice,st.p),"fresh gate slice");
            };
            copy_gate(alpha.p,ar.p);copy_gate(beta.p,br.p);
            strata::poly::conv4_silu(proj.p+low*C,state.p.p,c.p,qkv.p,C,n,st.p,nullptr,0,0);
            ck(hipGetLastError(),"conv4 launch");
            strata::poly::gdn_step(qkv.p,alpha.p,beta.p,dt.p,a.p,state.m.p,z.p+low*V,norm.p,
                                    gated.p,D,H,K,n,eps,st.p,nullptr,0,0);
            ck(hipGetLastError(),"stock gdn launch");
            ck(hipMemcpyAsync(host.p,state.p.p,4*P,hipMemcpyDeviceToHost,st.p),"copy B.past");
            ck(hipMemcpyAsync(host.p+P,state.m.p,4*M,hipMemcpyDeviceToHost,st.p),"copy B.s");
            ck(hipMemcpyAsync(host.p+P+M,gated.p,n*V*4,hipMemcpyDeviceToHost,st.p),"copy gated readout");
            Event e;
            ck(hipEventRecord(e.p,st.p),"record paired endpoint");
            ck(hipEventSynchronize(e.p),"fence paired endpoint");
            // A separate stream completion also surfaces asynchronous errors.
            ck(hipStreamSynchronize(st.p),"complete paired endpoint");
            auto end=host.p+P+M+n*V;
            if(!std::all_of(host.p,end,[](float v){return std::isfinite(v);}))
                throw std::runtime_error("nonfinite paired endpoint or gated readout");
            for(int ch=0;ch<C;++ch)
                for(int t=0;t<3;++t)
                    if(std::bit_cast<std::uint32_t>(host.p[ch*3+t])!=
                       std::bit_cast<std::uint32_t>(in[(high-3+t)*C+ch]))
                        throw std::runtime_error("noncausal B.past byte");
            output.insert(output.end(),host.p,end);
        };
        call(whole,0,57);
        call(split,0,19);
        call(split,19,57); // retained private device pair; no overwrite or restore
    } catch(...) {
        (void)hipStreamSynchronize(st.p); // drain before pinned/device buffers are destroyed
        throw;
    }
    return output;
}
void save(const char* file,const std::vector<float>& x) {
    // All three windows are already complete. Output requires zero process
    // status and exact size; failed write is removed, never used as evidence.
    Fd f{::open(file,O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600)};
    if(f.fd<0) throw std::runtime_error("fresh paired output required");
    const auto* p=reinterpret_cast<const char*>(x.data());
    std::size_t left=x.size()*4;
    while(left) {
        auto n=::write(f.fd,p,left);
        if(n<0&&errno==EINTR) continue;
        if(n<=0) {(void)::unlink(file); throw std::runtime_error("short paired output");}
        const auto count=static_cast<std::size_t>(n);
        p+=count;left-=count;
    }
    if(::fsync(f.fd)) {(void)::unlink(file); throw std::runtime_error("uncommitted paired output");}
}
template<class T>T number(std::string_view s,int base) {
    T v{};
    const auto r=std::from_chars(s.data(),s.data()+s.size(),v,base);
    if(r.ec!=std::errc{}||r.ptr!=s.data()+s.size()) throw std::invalid_argument("invalid numeric admission");
    return v;
}
}
int main(int argc,char** argv) {
    try {
        if(argc!=6||std::string_view(argv[1])!="--standalone-stock-gdn")
            throw std::invalid_argument("usage: --standalone-stock-gdn DEVICE EPS_F32_HEX FROZEN_PACK FRESH_OUTPUT");
        const int dev=number<int>(argv[2],10);
        if(std::string_view(argv[3]).size()!=8) throw std::invalid_argument("exact epsilon bits required");
        const float eps=std::bit_cast<float>(number<std::uint32_t>(argv[3],16));
        if(dev<0||!std::isfinite(eps)||eps<=0) throw std::invalid_argument("invalid device/epsilon");
        struct stat existing{};
        if(::lstat(argv[5],&existing)==0||errno!=ENOENT) throw std::invalid_argument("output is not fresh");
        const auto input=load(argv[4]);
        const auto output=replay(input,eps,dev);
        save(argv[5],output);
        if(std::printf("LEAP_STOCK_GDN_DONE ranges=0:57,0:19,19:57 observable=post-rms-silu-gate-pre-wo values=%zu\n",
                       output.size())<0||std::fflush(stdout)) throw std::runtime_error("completion write failed");
        return 0;
    } catch(const std::exception& e) {
        std::fprintf(stderr,"Leap stock GDN: %s\n",e.what());
        return 2;
    }
}
