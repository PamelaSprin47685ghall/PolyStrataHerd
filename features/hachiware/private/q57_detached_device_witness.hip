// Standalone private Hachi D256/nine-term candidate. No model or serving link.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace {
constexpr int width=256,old_rows=8;
struct Source {
    float query[width], key[old_rows][width],value[old_rows][width];
    float self_key[width],self_value[width];
};
struct Result {
    float value[width];
    unsigned status;
};

__global__ void detached_merge(const Source* x,Result* out) {
    __shared__ double dot[width], weights[old_rows+1];
    __shared__ unsigned bad;
    const unsigned c=threadIdx.x;
    if (c==0) bad=0;
    __syncthreads();
    for (int i=0;i<=old_rows;++i) {
        const auto k=i==old_rows ? x->self_key[c] : x->key[i][c];
        const auto v=i==old_rows ? x->self_value[c] : x->value[i][c];
        if (!isfinite(x->query[c]) || !isfinite(k) || !isfinite(v)) atomicOr(&bad,1u);
        dot[c]=static_cast<double>(x->query[c])*k;
        __syncthreads();
        for(unsigned half=width/2;half;half/=2) {
            if(c<half) dot[c]+=dot[c+half];
            __syncthreads();
        }
        if(c==0) weights[i]=dot[0]/16.;
        __syncthreads();
    }
    if (bad) {
        if(c==0) out->status=2;
        return;
    }
    if(c==0) {
        double maximum=weights[0],sum=0;
        for(int i=1;i<=old_rows;++i) maximum=fmax(maximum,weights[i]);
        for(auto& w:weights) { w=exp(w-maximum); sum+=w; }
        for(auto& w:weights) w/=sum;
    }
    __syncthreads();
    double v=weights[old_rows]*x->self_value[c];
    for(int i=0;i<old_rows;++i) v+=weights[i]*x->value[i][c];
    const auto packed=static_cast<float>(v);
    if(!isfinite(v) || !isfinite(packed)) atomicOr(&bad,1u);
    else out->value[c]=packed;
    __syncthreads();
    if(c==0) out->status=bad ? 2 : 1;
}

void require(bool ok,const char* why) {if(!ok) throw std::runtime_error(why);}
void hip_ok(hipError_t status,const char* why) {
    if(status==hipSuccess) return;
    std::fprintf(stderr,"%s: %s\n",why,hipGetErrorString(status));
    std::_Exit(3); // never free storage whose last use may still be in flight
}
struct Stream {
    hipStream_t p{};
    Stream(){hip_ok(hipStreamCreateWithFlags(&p,hipStreamNonBlocking),"stream");}
    ~Stream(){hip_ok(hipStreamSynchronize(p),"drain"); hip_ok(hipStreamDestroy(p),"destroy stream");}
};
struct Event {
    hipEvent_t p{};
    hipStream_t owner{};
    Event(){hip_ok(hipEventCreateWithFlags(&p,hipEventDisableTiming),"owned event");}
    ~Event(){require(!owner,"undrained event"); hip_ok(hipEventDestroy(p),"destroy event");}
    void record(hipStream_t stream) {
        require(!owner && stream,"overlapping event recording");
        hip_ok(hipEventRecord(p,stream),"record exact event");
        owner=stream;
    }
    void retire(hipStream_t stream) {
        require(owner && owner==stream,"wrong event owner");
        hip_ok(hipEventSynchronize(p),"retire exact event");
        owner=nullptr;
    }
};
template<class T> struct Device {
    T* p{};
    Device(){hip_ok(hipMalloc(reinterpret_cast<void**>(&p),sizeof(T)),"bounded allocation");}
    ~Device(){hip_ok(hipFree(p),"free detached");}
};
struct Pinned {
    Result* p{};
    Pinned(){hip_ok(hipHostMalloc(reinterpret_cast<void**>(&p),sizeof(Result)),"pinned readback");}
    ~Pinned(){hip_ok(hipHostFree(p),"free readback");}
};

struct Reader {unsigned slot; std::uint64_t tag;};
struct Slot {
    Device<Result> out;
    std::uint64_t writer_tag=0,reader_tag=0;
    Pinned observed;
    Event ready,done;
};

float exact(unsigned version,int c) {
    // Eight unnormalized weights 1, original self weight 2. We check
    // all channels; wrong self multiplicity cannot hide in the mean.
    const auto old_sum=8*(5*int(version)+c%7)+28;
    return float(old_sum+2*(11*int(version)-c%5))/10.f;
}
Source make_source(unsigned version,bool broken) {
    Source x{};
    x.query[0]=16;
    x.self_key[0]=std::log(2.f);
    for(int c=0;c<width;++c) {
        for(int i=0;i<old_rows;++i) x.value[i][c]=float(5*int(version)+i+c%7);
        x.self_value[c]=float(11*int(version)-c%5);
    }
    if(broken) x.self_value[255]=std::numeric_limits<float>::quiet_NaN();
    return x;
}

void run() {
    int devices=0;
    char pci[32]{};
    hip_ok(hipGetDeviceCount(&devices),"sole visible HIP device");
    require(devices==1,"expected exactly one visible device");
    hip_ok(hipSetDevice(0),"select device");
    hip_ok(hipDeviceGetPCIBusId(pci,sizeof(pci),0),"PCI identity");
    require(std::string_view(pci)=="0000:07:00.0","wrong physical device");
    Slot slots[2];
    Device<Source> source;
    Device<Result> stock;
    Pinned original;
    Stream writer,reader; // both streams retire before any backing is freed
    std::uint64_t serial=0;
    int current=-1;
    Result sentinel{};
    std::fill_n(sentinel.value,width,-999.f);
    hip_ok(hipMemcpy(stock.p,&sentinel,sizeof(Result),hipMemcpyHostToDevice),"sealed stock vector");
    const auto publish=[&](unsigned index,unsigned version,bool broken) {
        auto& s=slots[index];
        if(int(index)==current || s.reader_tag || s.ready.owner || s.done.owner) return false;
        const auto host=make_source(version,broken);
        hip_ok(hipMemcpy(source.p,&host,sizeof(Source),hipMemcpyHostToDevice),"load exact self and bank");
        hipLaunchKernelGGL(detached_merge,dim3(1),dim3(width),0,writer.p,source.p,s.out.p);
        hip_ok(hipGetLastError(),"detached merge");
        s.ready.record(writer.p);
        s.ready.retire(writer.p);
        unsigned state=0;
        const auto* status=reinterpret_cast<const std::byte*>(s.out.p)+offsetof(Result,status);
        hip_ok(hipMemcpy(&state,status,sizeof(state),hipMemcpyDeviceToHost),"retired writer status");
        if(state!=1) return false; // Current handle and stock are untouched.
        require(serial!=std::numeric_limits<std::uint64_t>::max(),"writer generation exhausted");
        s.writer_tag=++serial;
        current=int(index);
        return true;
    };
    const auto lend=[&] {
        require(current>=0,"no candidate publication");
        auto& s=slots[unsigned(current)];
        require(!s.reader_tag && s.writer_tag,"pending/missing candidate reader");
        s.reader_tag=s.writer_tag;
        return Reader{unsigned(current),s.reader_tag};
    };
    const auto read=[&](Reader t,unsigned version) {
        auto& s=slots[t.slot];
        if(!t.tag || s.reader_tag!=t.tag || s.writer_tag!=t.tag) return false;
        hip_ok(hipMemcpyAsync(s.observed.p,s.out.p,sizeof(Result),hipMemcpyDeviceToHost,reader.p),"last-use copy");
        s.done.record(reader.p);
        s.done.retire(reader.p);
        require(s.observed.p->status==1,"retained candidate result poisoned");
        for(int c=0;c<width;++c)
            require(std::fabs(s.observed.p->value[c]-exact(version,c))<2.e-5f,"wrong detached same-support result");
        s.reader_tag=0;
        return true;
    };

    require(publish(0,1,false),"first detached candidate");
    const auto old=lend(); // A reserved delayed reader must own old slot before submission.
    require(publish(1,2,false),"second detached candidate");
    require(!publish(0,3,false),"reserved slot was overwritten");
    require(read(old,1),"old slot failed");
    require(read(lend(),2),"new slot failed");
    require(!publish(0,3,true) && current==1,"bad self replaced published output");
    require(read(lend(),2),"failed candidate corrupted previous output");
    hip_ok(hipMemcpy(original.p,stock.p,sizeof(Result),hipMemcpyDeviceToHost),"original fallback bytes");
    for(int c=0;c<width;++c) require(original.p->value[c]==sentinel.value[c],"stock fallback overwritten");
    require(publish(0,3,false),"drained slot failed reuse");
    const auto reused=lend();
    require(!read(old,1) && read(reused,3),"stale or reused reader identity incorrect");
}
} // namespace

int main(int argc,char** argv) {
    if(argc!=2 || std::string_view(argv[1])!="--authorized-idle-gpu") return 2;
    try { run(); }
    catch(const std::exception& e) { std::fprintf(stderr,"Hachi detached witness: %s\n",e.what()); return 1; }
    std::puts("HACHI_Q57_DETACHED_D256_DEVICE_PASS rows=8+1 heads=1 streams=2");
}
