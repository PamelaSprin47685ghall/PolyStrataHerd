#include "native_saw_q51_prepared_device.hpp"
#include "native_saw_device_merge_kernel.hpp"

#include <strata/poly/kernels.hpp>
#include <cstdio>
#include <cstdlib>

namespace herd::kv::p1 {
namespace {
using P=Q51PreparedProjection;
namespace dm=device_merge;
namespace sg=herd::saw::gpu;
constexpr unsigned tile_rows=8;
struct Workspace {
    dm::Summary states[P::queries];
    std::uint16_t keys[tile_rows*P::width];
    sg::Status flags[tile_rows];
};

bool device_span(P::Allocation r,int device,bool base_only=false) noexcept {
    hipPointerAttribute_t attr{};
    void* base=nullptr;
    std::size_t bytes=0;
    if (!r.base || !r.bytes || hipPointerGetAttributes(&attr,r.base)!=hipSuccess ||
        attr.type!=hipMemoryTypeDevice || attr.isManaged || attr.device!=device ||
        hipMemGetAddressRange(&base,&bytes,const_cast<void*>(r.base))!=hipSuccess || !base)
        return false;
    const auto address=reinterpret_cast<std::uintptr_t>(r.base);
    const auto start=reinterpret_cast<std::uintptr_t>(base);
    return (!base_only || address==start) && address>=start &&
           address-start<=bytes && r.bytes<=bytes-(address-start);
}
bool current(NativeCaptureOwner owner,hipStream_t stream) noexcept {
    int device=-1;
    hipStreamCaptureStatus mode{};
    return owner.engine && stream && hipGetDevice(&device)==hipSuccess && device==owner.device &&
           hipStreamIsCapturing(stream,&mode)==hipSuccess && mode==hipStreamCaptureStatusNone;
}
void drain(hipStream_t stream) noexcept {
    if (hipStreamSynchronize(stream)==hipSuccess) return;
    std::fputs("SAW prepared full-head stage: owner stream retirement unknown\n",stderr);
    std::_Exit(1);
}
} // namespace

Status stage_q51_prepared_device(P& selection,const P::Binding& b,std::uint64_t lease_id,
                                 Q51PreparedStage& out) noexcept {
    out=Q51PreparedStage{};
    out.identity=b;
    out.lease_id=lease_id;
    auto stream=reinterpret_cast<hipStream_t>(const_cast<void*>(b.owner.stream));
    // Once this adapter claims a stage, every returned failure is explicitly
    // known retired for this exact operation. Pre-claim refusal submitted none.
    P::Geometry groups{};
    const auto granted=selection.claim_stage(b,lease_id,groups);
    if (granted!=Status::ok) return granted;
    out.work=P::Work::retired_failure;
    if (!current(b.owner,stream) || !device_span(b.candidate,b.owner.device,true) ||
        !device_span(b.arena,b.owner.device,true) || !device_span(b.query,b.owner.device) ||
        !device_span(b.gate,b.owner.device) || !device_span(b.original,b.owner.device) ||
        !device_span(b.live_out,b.owner.device))
        return Status::invalid;
    void* raw=nullptr;
    if (hipMalloc(&raw,sizeof(Workspace))!=hipSuccess) return Status::invalid;
    auto* ws=static_cast<Workspace*>(raw);
    auto* dst=static_cast<float*>(const_cast<void*>(b.candidate.base));
    const auto* q=static_cast<const float*>(b.query.base);
    const auto* arena=static_cast<const std::byte*>(b.arena.base);
    const auto* gate=static_cast<const float*>(b.gate.base)+P::width;
    const auto poison=std::numeric_limits<float>::quiet_NaN();
    out.query.fill(poison); out.gate.fill(poison); out.pre_gate.fill(poison);
    std::array<dm::Summary,P::queries> status{};
    auto result=hipMemcpyAsync(out.query.data(),q,sizeof(out.query),hipMemcpyDeviceToHost,stream);
    constexpr auto head_bytes=P::width*sizeof(float);
    if (result==hipSuccess)
        result=hipMemcpy2DAsync(out.gate.data(),head_bytes,gate,2*head_bytes,
                               head_bytes,P::queries,hipMemcpyDeviceToHost,stream);
    // Separate producer-address math (not derived from consumer tiles).
    constexpr auto cap=long_g64::Layout::min_rows;
    constexpr auto layer39=9*cap*816;
    const auto plane=[&](auto& detached,std::size_t at,std::size_t stride,std::size_t w) {
        if (result!=hipSuccess) return;
        if (at>b.arena.bytes || (P::endpoint-1)*stride+w>b.arena.bytes-at ||
            detached.size()!=P::endpoint*w) {
            result=hipErrorInvalidValue;
            return;
        }
        result=hipMemcpy2DAsync(detached.data(),w,arena+at,stride,w,P::endpoint,
                               hipMemcpyDeviceToHost,stream);
    };
    for (std::size_t h=0;h<P::physical_heads;++h) {
        auto& copy=out.packed[h];
        plane(copy.key_codes,layer39+136*cap*h,128,128);
        plane(copy.key_scales,layer39+136*cap*h+128*cap,8,8);
        plane(copy.value_codes,layer39+272*cap+256*h,512,256);
        plane(copy.value_scales,layer39+784*cap+16*h,32,16);
    }
    if (result==hipSuccess) result=hipMemsetAsync(&ws->states,0,sizeof(ws->states),stream);
    for (std::size_t h=0;h<groups.size() && result==hipSuccess;++h) {
        for (const auto& t:groups[h]) {
            if (result!=hipSuccess) break;
            const auto n=t.rows.count;
            const sg::ConstFineKeyRows key{
                reinterpret_cast<const std::uint8_t*>(arena+t.planes[0].offset),
                reinterpret_cast<const std::uint16_t*>(arena+t.planes[1].offset),n};
            const dm::PolyQ8ValueHead val{
                reinterpret_cast<const std::int8_t*>(arena+t.planes[2].offset),
                reinterpret_cast<const std::uint16_t*>(arena+t.planes[3].offset),
                t.planes[2].stride,t.planes[3].stride/sizeof(std::uint16_t),n};
            result=sg::decode_fine_key_g64_native_f16(key,0,n,ws->keys,P::width,ws->flags,stream);
            // Reuse this decoded physical tile for each of its eight actual
            // query heads before the one stream lets the next decode reuse it.
            constexpr auto repeat=P::queries/P::physical_heads;
#if defined(HERD_SAW_Q51_GROUPED_MERGE)
            static_assert(repeat==8);
            if (result==hipSuccess) {
                hipLaunchKernelGGL((dm::merge_group8<tile_rows>),dim3(repeat),dim3(P::width),0,stream,
                    &ws->states[h*repeat],q+h*repeat*P::width,ws->keys,ws->flags,val,
                    t.rows.first,static_cast<unsigned>(n),P::endpoint);
                result=hipGetLastError();
            }
#else
            for (std::size_t i=h*repeat;i<(h+1)*repeat && result==hipSuccess;++i) {
                hipLaunchKernelGGL((dm::merge_tile<tile_rows>),dim3(1),dim3(P::width),0,stream,
                    &ws->states[i],q+i*P::width,ws->keys,ws->flags,val,t.rows.first,
                    static_cast<unsigned>(n),P::endpoint);
                result=hipGetLastError();
            }
#endif
        }
    }
    for (std::size_t i=0;i<P::queries && result==hipSuccess;++i) {
        hipLaunchKernelGGL(dm::normalize_candidate,dim3(1),dim3(P::width),0,stream,
            &ws->states[i],P::endpoint,dst+i*P::width);
        result=hipGetLastError();
    }
    if (result==hipSuccess)
        result=hipMemcpyAsync(status.data(),&ws->states,sizeof(ws->states),hipMemcpyDeviceToHost,stream);
    if (result==hipSuccess)
        result=hipMemcpyAsync(out.pre_gate.data(),dst,sizeof(out.pre_gate),hipMemcpyDeviceToHost,stream);
    drain(stream);
    if (hipFree(raw)!=hipSuccess || result!=hipSuccess) return Status::invalid;
    if (!current(b.owner,stream) || !selection.remains_staged(b,lease_id)) return Status::stale;
    const auto finite=[](const auto& values){
        return std::all_of(values.begin(),values.end(),[](float x){return std::isfinite(x);});
    };
    if (!finite(out.query) || !finite(out.gate) || !finite(out.pre_gate))
        return Status::invalid;
    for (std::size_t i=0;i<P::queries;++i) {
        const auto& s=status[i];
        if (s.error || s.next!=P::endpoint || !(s.mass>0.) ||
            !std::isfinite(s.mass) || !std::isfinite(s.max)) return Status::invalid;
        out.heads[i]={i,i/(P::queries/P::physical_heads),P::width,P::endpoint,true};
    }

    // Same native kernel and gate source, but an entirely separate destination.
    // Validate all independent head states before this private in-place gate.
    out.gated.fill(poison);
    try {
        strata::poly::mul_sigmoid(dst,gate,
                                 P::width,P::queries,2*P::width,false,stream);
        result=hipGetLastError();
        if (result==hipSuccess)
            result=hipMemcpyAsync(out.gated.data(),dst,sizeof(out.gated),hipMemcpyDeviceToHost,stream);
    } catch (...) {
        drain(stream);
        return Status::invalid;
    }
    drain(stream);
    if (result!=hipSuccess || !finite(out.gated))
        return Status::invalid;
    if (!current(b.owner,stream) || !selection.remains_staged(b,lease_id)) return Status::stale;
    out.work=P::Work::retired_ready;
    return Status::ok;
}
} // namespace herd::kv::p1
