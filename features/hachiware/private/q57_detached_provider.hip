#include "q57_detached_provider.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace herd::hachiware::sage::q57_device {
struct Provider::Packet {
    Source source;
    double result[width];
    unsigned status;
};
namespace {
template<class Packet> __global__ void candidate(Packet* p) {
    __shared__ double reduction[width],score[retained+1];
    __shared__ unsigned bad;
    const auto c=threadIdx.x;
    const auto& x=p->source;
    if (c==0) bad=0;
    __syncthreads();
    for (int i=0;i<=retained;++i) {
        const auto k=i==retained ? double(x.self_key[c]) : x.key[i][c];
        const auto v=i==retained ? double(x.self_value[c]) : x.value[i][c];
        if (!isfinite(k) || !isfinite(v) || !isfinite(x.query[c])) atomicOr(&bad,1u);
        reduction[c]=double(x.query[c])*k;
        __syncthreads();
        for (unsigned step=width/2;step;step/=2) {
            if(c<step) reduction[c]+=reduction[c+step];
            __syncthreads();
        }
        if(c==0) {
            score[i]=reduction[0]/16.;
            if (!isfinite(score[i])) atomicOr(&bad,1u);
        }
        __syncthreads();
    }
    if (bad) {if(c==0) p->status=2; return;}
    if(c==0) {
        double top=score[0],mass=0;
        for(int i=1;i<=retained;++i) top=fmax(top,score[i]);
        for(auto& value:score) {value=exp(value-top); mass+=value;}
        for(auto& value:score) value/=mass;
    }
    __syncthreads();
    double out=score[retained]*x.self_value[c];
    for(int i=0;i<retained;++i) out+=score[i]*x.value[i][c];
    if(isfinite(out)) p->result[c]=out; else atomicOr(&bad,1u);
    __syncthreads();
    if(c==0) p->status=bad ? 2 : 1;
}
}

bool Provider::open() noexcept {
    if(device_ || host_ || event_ || used_ || quarantined_ ||
        hipGetDevice(&device_id_)!=hipSuccess || device_id_<0) return false;
    // Default system fence is retained, timing disabled only.
    return hipMalloc(reinterpret_cast<void**>(&device_),sizeof(Packet))==hipSuccess &&
        hipHostMalloc(reinterpret_cast<void**>(&host_),sizeof(Packet))==hipSuccess &&
        hipEventCreateWithFlags(&event_,hipEventDisableTiming)==hipSuccess;
}

Provider::~Provider() {
    // Unknown completion is never evidence of last-use retirement.
    int actual=-1;
    if(quarantined_ || hipGetDevice(&actual)!=hipSuccess || actual!=device_id_) return;
    if(event_) (void)hipEventDestroy(event_);
    if(host_) (void)hipHostFree(host_);
    if(device_) (void)hipFree(device_);
}

std::optional<Result> Provider::run(const Source& source,hipStream_t stream,int device) noexcept {
    int actual=-1;
    hipStreamCaptureStatus capture{};
    if (!device_ || !host_ || !event_ || used_ || quarantined_ || !stream ||
        device!=device_id_ || hipGetDevice(&actual)!=hipSuccess || actual!=device ||
        hipStreamIsCapturing(stream,&capture)!=hipSuccess || capture!=hipStreamCaptureStatusNone)
        return std::nullopt;
    used_=true;
    host_->source=source;
    host_->status=0;
    std::fill_n(host_->result,width,std::numeric_limits<double>::quiet_NaN());
    // All work and the final system-scope event are enqueued on one
    // explicitly uncaptured actual owner stream. No destructor frees
    // either packet before successful retirement of work that may use it.
    auto state=hipMemcpyAsync(device_,host_,sizeof(Packet),hipMemcpyHostToDevice,stream);
    if(state==hipSuccess) {
        hipLaunchKernelGGL(candidate<Packet>,dim3(1),dim3(width),0,stream,device_);
        state=hipGetLastError();
    }
    if(state==hipSuccess) state=hipMemcpyAsync(host_,device_,sizeof(Packet),hipMemcpyDeviceToHost,stream);
    if(state==hipSuccess) state=hipEventRecord(event_,stream);
    if(state!=hipSuccess) {
        quarantined_=hipStreamSynchronize(stream)!=hipSuccess;
        return std::nullopt;
    }
    if(hipEventSynchronize(event_)!=hipSuccess) {
        quarantined_=true;
        return std::nullopt;
    }
    if(host_->status!=1 ||
        !std::all_of(host_->result,host_->result+width,[](double x){return std::isfinite(x);}))
        return std::nullopt;
    Result out{};
    std::copy_n(host_->result,width,out.begin());
    return out;
}

} // namespace herd::hachiware::sage::q57_device
