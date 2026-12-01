#include "q57_factor_device_provider.hpp"
#include "q57_factor_math_device.hpp"

#include <hip/hip_runtime.h>
#include <cstddef>
#include <limits>

namespace herd::hachiware::sage::q57_factor_device {
using q57_contract::rows;
using q57_contract::width;
struct Provider::Packet {
    Source in;
    OutputReceipt out;
};
namespace {
template<class Packet> __global__ void direct(Packet* p) {
    const auto& s=p->in;
    q57_factor_math_device::run_block(s,s.query,s.self_key,s.self_value,57,p->out);
}
}

bool Provider::open() noexcept {
    if(device_ || host_ || event_ || used_ || quarantined_ ||
        hipGetDevice(&device_id_)!=hipSuccess || device_id_<0) return false;
    return hipMalloc(reinterpret_cast<void**>(&device_),sizeof(Packet))==hipSuccess &&
        hipHostMalloc(reinterpret_cast<void**>(&host_),sizeof(Packet))==hipSuccess &&
        hipEventCreateWithFlags(&event_,hipEventDisableTiming)==hipSuccess;
}

Provider::~Provider() {
    int actual=-1;
    if(quarantined_ || hipGetDevice(&actual)!=hipSuccess || actual!=device_id_) return;
    if(event_) (void)hipEventDestroy(event_);
    if(host_) (void)hipHostFree(host_);
    if(device_) (void)hipFree(device_);
}

std::optional<Vector> Provider::run(const Source& source,hipStream_t stream,int device) noexcept {
    int actual=-1;
    hipStreamCaptureStatus capture{};
    if(!device_ || !host_ || !event_ || used_ || quarantined_ || !stream || device!=device_id_ ||
       hipGetDevice(&actual)!=hipSuccess || actual!=device ||
       hipStreamIsCapturing(stream,&capture)!=hipSuccess || capture!=hipStreamCaptureStatusNone)
        return std::nullopt;
    used_=true;
    host_->in=source;
    host_->out.status=0;
    std::fill_n(host_->out.values,width,std::numeric_limits<double>::quiet_NaN());
    // Different endpoints and extents: only Source goes to the device,
    // only OutputReceipt comes back. Nothing names engine output memory.
    auto* result_bytes=reinterpret_cast<std::byte*>(device_)+offsetof(Packet,out);
    auto state=hipMemcpyAsync(device_,&host_->in,sizeof(Source),hipMemcpyHostToDevice,stream);
    if(state==hipSuccess) {
        hipLaunchKernelGGL(direct<Packet>,dim3(1),dim3(width),0,stream,device_);
        state=hipGetLastError();
    }
    if(state==hipSuccess) state=hipMemcpyAsync(&host_->out,result_bytes,sizeof(OutputReceipt),hipMemcpyDeviceToHost,stream);
    if(state==hipSuccess) state=hipEventRecord(event_,stream);
    if(state!=hipSuccess) {
        quarantined_=hipStreamSynchronize(stream)!=hipSuccess;
        return std::nullopt;
    }
    if(hipEventSynchronize(event_)!=hipSuccess) {
        quarantined_=true;
        return std::nullopt;
    }
    retired_rejection_=host_->out.status==2;
    if(host_->out.status!=1 ||
       !std::all_of(host_->out.values,host_->out.values+width,[](double x){return std::isfinite(x);}))
        return std::nullopt;
    Vector output{};
    std::copy_n(host_->out.values,width,output.begin());
    return output;
}
} // namespace herd::hachiware::sage::q57_factor_device
