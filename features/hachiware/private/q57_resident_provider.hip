#include "q57_resident_provider.hpp"
#include "q57_factor_math_device.hpp"
#include <hip/hip_runtime.h>

namespace herd::hachiware::sage::q57_resident {
struct Provider::Result {double values[width]; unsigned status;};
namespace {
template<class Result> __global__ void resident_attention(const Factors* f,const Query* q,
                                                           unsigned position,Result* out) {
    q57_factor_math_device::run_block(*f,q->post_rope_q,q->self_k,q->self_v,position,*out);
}
template<class T> bool allocate(T*& dst) noexcept {
    return hipMalloc(reinterpret_cast<void**>(&dst),sizeof(T))==hipSuccess;
}
template<class T> bool pin(T*& dst) noexcept {
    return hipHostMalloc(reinterpret_cast<void**>(&dst),sizeof(T))==hipSuccess;
}
bool system_event(hipEvent_t& e) noexcept {
    return hipEventCreateWithFlags(&e,hipEventDisableTiming)==hipSuccess;
}
template<class T> std::uintptr_t id(T p) noexcept {return reinterpret_cast<std::uintptr_t>(p);}
bool stream_ok(hipStream_t stream,int device) noexcept {
    int current=-1;
    hipStreamCaptureStatus capture{};
    return stream && hipGetDevice(&current)==hipSuccess && current==device &&
           hipStreamIsCapturing(stream,&capture)==hipSuccess && capture==hipStreamCaptureStatusNone;
}
bool valid_factors(const Factors& x,std::uint64_t horizon) noexcept {
    if (horizon<rows || horizon>std::numeric_limits<TokenId>::max() ||
        x.rotary_dimensions<2 || x.rotary_dimensions>width || x.rotary_dimensions%2 ||
        !std::isfinite(x.theta_scale) || x.theta_scale<=0 || x.theta_scale>1) return false;
    for(std::size_t i=0;i<rows;++i)
        if(x.positions[i]!=horizon-rows+i || !std::isfinite(x.key_coefficient[i]) ||
            !std::isfinite(x.value_coefficient[i])) return false;
    for(std::size_t c=0;c<width;++c)
        if(!std::isfinite(x.key_basis[c]) || !std::isfinite(x.value_basis[c])) return false;
    return true;
}
}

bool Provider::open(Scope base,const kv::Digest& model,const kv::Digest& rotary) noexcept {
    static_assert(sizeof(Result)==2056);
    int actual=-1;
    const auto pin_valid=[](const auto& d){return std::any_of(d.begin(),d.end(),[](auto b){return b!=0;});};
    if(slots_ || resident_[0] || quarantined_ || !pin_valid(model) || !pin_valid(rotary) ||
       hipGetDevice(&actual)!=hipSuccess || actual!=base.device || actual<0) return false;
    device_=actual;
    model_=model; rotary_=rotary;
    if(!allocate(resident_[0]) || !allocate(resident_[1]) || !pin(upload_) ||
       !allocate(device_query_) || !pin(host_query_) || !allocate(device_result_) || !pin(host_result_) ||
       !system_event(writes_[0]) || !system_event(writes_[1]) || !system_event(read_)) return false;
    slots_.emplace(base);
    return true;
}
Provider::~Provider() {
    int actual=-1;
    if(quarantined_ || active_read_ || hipGetDevice(&actual)!=hipSuccess || actual!=device_)return;
    if(read_) (void)hipEventDestroy(read_);
    for(auto e:writes_) if(e)(void)hipEventDestroy(e);
    if(host_result_) (void)hipHostFree(host_result_);
    if(device_result_) (void)hipFree(device_result_);
    if(host_query_) (void)hipHostFree(host_query_);
    if(device_query_) (void)hipFree(device_query_);
    if(upload_) (void)hipHostFree(upload_);
    for(auto* slot:resident_) if(slot)(void)hipFree(slot);
}

bool Provider::publish(Scope next,Scope accepted,const kv::Digest& model,const kv::Digest& rotary,
        const Factors& factors,hipStream_t stream) noexcept {
    if(!slots_ || quarantined_ || model!=model_ || rotary!=rotary_ || next.device!=device_ ||
       !stream_ok(stream,device_) || !valid_factors(factors,next.epoch.committed)) return false;
    const auto slot=unsigned(next_slot_);
    auto writer=slots_->stage(slot,next,accepted,id(stream),id(writes_[slot]));
    if(!writer) return false; // Includes reserved old input, even after its event but before release.
    *upload_=factors;
    auto state=hipMemcpyAsync(resident_[slot],upload_,sizeof(Factors),hipMemcpyHostToDevice,stream);
    if(state==hipSuccess) state=hipEventRecord(writes_[slot],stream);
    if(state!=hipSuccess) {
        const bool retired=hipStreamSynchronize(stream)==hipSuccess;
        quarantined_=!retired;
        (void)slots_->finish(*writer,accepted,retired,false);
        return false;
    }
    if(hipEventSynchronize(writes_[slot])!=hipSuccess){quarantined_=true;return false;}
    if(!slots_->finish(*writer,accepted,true,true)) return false;
    next_slot_=1-next_slot_;
    return true;
}

std::optional<Token> Provider::lend(Scope scope,TokenId pos,hipStream_t stream) noexcept {
    if(!slots_ || quarantined_ || active_read_ || scope.device!=device_ || !stream_ok(stream,device_))
        return std::nullopt;
    active_read_=slots_->lend(scope,pos,id(stream),id(read_));
    reader_retired_=false;
    return active_read_;
}

std::optional<Vector> Provider::run(const Token& reader,const Query& query) noexcept {
    auto stream=reinterpret_cast<hipStream_t>(reader.stream);
    if(!slots_ || quarantined_ || !active_read_ || !(*active_read_==reader) ||
       reader_retired_ || !stream_ok(stream,device_)) return std::nullopt;
    *host_query_=query;
    auto state=hipMemcpyAsync(device_query_,host_query_,sizeof(Query),hipMemcpyHostToDevice,stream);
    if(state==hipSuccess) {
        hipLaunchKernelGGL(resident_attention<Result>,dim3(1),dim3(width),0,stream,
            resident_[reader.slot],device_query_,static_cast<unsigned>(reader.scope.epoch.committed),device_result_);
        state=hipGetLastError();
    }
    if(state==hipSuccess) state=hipMemcpyAsync(host_result_,device_result_,sizeof(Result),hipMemcpyDeviceToHost,stream);
    if(state==hipSuccess) state=hipEventRecord(read_,stream);
    if(state!=hipSuccess) {
        const bool retired=hipStreamSynchronize(stream)==hipSuccess;
        quarantined_=!retired;
        reader_retired_=slots_->retire_event(reader,retired);
        return std::nullopt;
    }
    if(hipEventSynchronize(read_)!=hipSuccess){quarantined_=true;return std::nullopt;}
    reader_retired_=slots_->retire_event(reader,true);
    if(!reader_retired_ || host_result_->status!=1 ||
       !std::all_of(host_result_->values,host_result_->values+width,[](double v){return std::isfinite(v);}))
        return std::nullopt;
    Vector out{};
    std::copy_n(host_result_->values,width,out.begin());
    return out;
}

bool Provider::release(const Token& reader) noexcept {
    if(!slots_ || quarantined_ || !active_read_ || !(*active_read_==reader) ||
       !reader_retired_ || !slots_->release(reader)) return false;
    active_read_.reset();
    reader_retired_=false;
    return true;
}
} // namespace herd::hachiware::sage::q57_resident
