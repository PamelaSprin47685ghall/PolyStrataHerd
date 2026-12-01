#include "q57_projection_stage.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <limits>

namespace herd::hachiware::sage::q57_projection {
struct Stage::Host {
    float candidate_head[width],stock[cells],alternate[cells];
};
namespace {
bool device_span(const float* p,std::size_t n,int device) noexcept {
    if (!p || !n) return false;
    hipPointerAttribute_t attr{};
    void* base=nullptr;
    std::size_t size=0;
    if (hipPointerGetAttributes(&attr,p)!=hipSuccess || attr.type!=hipMemoryTypeDevice ||
        attr.isManaged || attr.device!=device ||
        hipMemGetAddressRange(&base,&size,const_cast<float*>(p))!=hipSuccess || !base) return false;
    const auto a=reinterpret_cast<std::uintptr_t>(p), b=reinterpret_cast<std::uintptr_t>(base);
    return a%alignof(float)==0 && a>=b && a-b<=size && n<=size-(a-b);
}
bool disjoint(const float* a,std::size_t an,const float* b,std::size_t bn) noexcept {
    const auto x=reinterpret_cast<std::uintptr_t>(a), y=reinterpret_cast<std::uintptr_t>(b);
    return x<=y ? y-x>=an : x-y>=bn;
}
bool live_stream(hipStream_t stream,int device) noexcept {
    int current=-1;
    hipStreamCaptureStatus graph{};
    return stream && hipGetDevice(&current)==hipSuccess && current==device &&
           hipStreamIsCapturing(stream,&graph)==hipSuccess && graph==hipStreamCaptureStatusNone;
}
}

bool Stage::open() noexcept {
    if (detached_ || host_ || writer_ || consumer_ || used_ ||
        hipGetDevice(&device_)!=hipSuccess || device_<0) return false;
    return hipMalloc(reinterpret_cast<void**>(&detached_),cells*sizeof(float))==hipSuccess &&
        hipHostMalloc(reinterpret_cast<void**>(&host_),sizeof(Host))==hipSuccess &&
        hipEventCreateWithFlags(&writer_,hipEventDisableTiming)==hipSuccess &&
        hipEventCreateWithFlags(&consumer_,hipEventDisableTiming)==hipSuccess;
}
Stage::~Stage() {
    int current=-1;
    if (quarantined_ || (lent_ && !retired_) || hipGetDevice(&current)!=hipSuccess || current!=device_)
        return;
    if (consumer_) (void)hipEventDestroy(consumer_);
    if (writer_) (void)hipEventDestroy(writer_);
    if (host_) (void)hipHostFree(host_);
    if (detached_) (void)hipFree(detached_);
}

std::optional<Stage::Proof> Stage::after_stock_gate(const Call& call,const float* stock_gate,
        const std::array<double,width>& candidate,NativeGate gate,int device) noexcept {
    constexpr auto full=cells*sizeof(float), gate_span=((heads-1)*2*width+width)*sizeof(float);
    const auto stream=reinterpret_cast<hipStream_t>(const_cast<void*>(call.stream));
    if (!detached_ || !host_ || !writer_ || !consumer_ || used_ || quarantined_ ||
        call.rows!=1 || call.quantized_rows || call.quantized_input || !call.engine || !call.weight ||
        !gate || !call.output || device!=device_ || !live_stream(stream,device) ||
        !device_span(call.input,full,device) || !device_span(stock_gate,gate_span,device) ||
        !disjoint(detached_,full,call.input,full) || !disjoint(detached_,full,stock_gate,gate_span) ||
        !disjoint(detached_,full,call.output,full)) return std::nullopt;
    used_=true;
    stream_=stream;
    for (std::size_t c=0;c<width;++c) {
        if (!std::isfinite(candidate[c]) ||
            std::abs(candidate[c])>std::numeric_limits<float>::max()) return std::nullopt;
        host_->candidate_head[c]=static_cast<float>(candidate[c]);
    }
    auto status=hipMemcpyAsync(detached_,call.input,full,hipMemcpyDeviceToDevice,stream);
    if (status==hipSuccess)
        status=hipMemcpyAsync(detached_+selected*width,host_->candidate_head,width*sizeof(float),
                              hipMemcpyHostToDevice,stream);
    if (status==hipSuccess) {
        gate(detached_+selected*width,stock_gate+selected*2*width,width,1,2*width,false,stream);
        status=hipGetLastError();
    }
    if (status==hipSuccess) status=hipMemcpyAsync(host_->stock,call.input,full,hipMemcpyDeviceToHost,stream);
    if (status==hipSuccess) status=hipMemcpyAsync(host_->alternate,detached_,full,hipMemcpyDeviceToHost,stream);
    if (status==hipSuccess) status=hipEventRecord(writer_,stream);
    if (status!=hipSuccess) {
        quarantined_=hipStreamSynchronize(stream)!=hipSuccess;
        return std::nullopt;
    }
    if (hipEventSynchronize(writer_)!=hipSuccess) {
        quarantined_=true;
        return std::nullopt;
    }
    if (!audit(host_->stock,host_->alternate)) return std::nullopt;
    ready_=true;
    return Proof{detached_,host_->stock,host_->alternate};
}

bool Stage::lend(const float* input) noexcept {
    if (!ready_ || lent_ || quarantined_ || input!=detached_ || !live_stream(stream_,device_)) return false;
    lent_=true;
    return true;
}
bool Stage::retire_after_projection(hipStream_t stream) noexcept {
    if (!lent_ || retired_ || quarantined_ || stream!=stream_ || !live_stream(stream,device_)) return false;
    if (hipEventRecord(consumer_,stream)!=hipSuccess || hipEventSynchronize(consumer_)!=hipSuccess) {
        quarantined_=true;
        return false;
    }
    retired_=true;
    return true;
}

} // namespace herd::hachiware::sage::q57_projection
