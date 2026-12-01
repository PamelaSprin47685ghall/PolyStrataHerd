#include "native_saw_staged512_reader.hpp"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function" // old singleton normalizer stays in HIP launcher TU
#include "native_saw_bounded_batch_hip.hpp"
#pragma clang diagnostic pop
#include <cstdio>
#include <cstdlib>

namespace herd::kv::p1 {
namespace {
struct Workspace {
    alignas(16) dm::Summary states[16];
    SawBoundedDecodeScratch decode;
    float detached[16*256];
};
struct Span {
    std::uintptr_t first;
    std::size_t bytes;
};
bool bind_device(const void* p,std::size_t n,int device,bool whole,Span& out) noexcept {
    hipPointerAttribute_t attr{};
    void* base=nullptr;
    std::size_t bytes=0;
    if (!p || !n || hipPointerGetAttributes(&attr,p)!=hipSuccess ||
        attr.type!=hipMemoryTypeDevice || attr.isManaged || attr.device!=device ||
        hipMemGetAddressRange(&base,&bytes,const_cast<void*>(p))!=hipSuccess || !base)
        return false;
    const auto at=reinterpret_cast<std::uintptr_t>(p), b=reinterpret_cast<std::uintptr_t>(base);
    if ((whole && at!=b) || at<b || at%alignof(float) || at-b>bytes ||
        n>bytes-(at-b) || n>std::numeric_limits<std::uintptr_t>::max()-at)
        return false;
    out={at,n};
    return true;
}
bool disjoint(Span a,Span b) noexcept {
    return a.first<=b.first ? b.first-a.first>=a.bytes : a.first-b.first>=b.bytes;
}
Status map_flat(void* ctx,const long_g64::ReadTile& tile,SawMappedTile& map) noexcept {
    const auto a=*static_cast<Span*>(ctx);
    for (std::size_t i=0;i<map.size();++i) {
        const auto& p=tile.planes[i];
        if (p.offset>a.bytes || p.extent>a.bytes-p.offset) return Status::invalid;
        map[i]={a.first+p.offset,a.first,a.bytes};
    }
    return Status::ok;
}
void drain(hipStream_t stream) noexcept {
    if (hipStreamSynchronize(stream)==hipSuccess) return;
    std::fputs("SAW staged512 read retirement unknown\n",stderr);
    std::_Exit(1);
}
} // namespace

std::size_t saw_staged512_workspace_bytes() noexcept { return sizeof(Workspace); }

Status read_staged512_layer(const NativeSawCapture& capture,NativeCaptureOwner owner,SeqKey seq,
        Epoch old,const long_g64::Layout& layout,const void* arena,std::size_t arena_bytes,
        const float* native_query,int layer,std::uint64_t pos,
        void* workspace,std::size_t bytes,SawStaged512Read& out) noexcept {
    if (pos>=NativeSawCapture::staged_resident_limit || layout.rows()!=long_g64::Layout::min_rows ||
        arena_bytes!=layout.arena_bytes() || bytes!=sizeof(Workspace) || !owner.stream ||
        reinterpret_cast<std::uintptr_t>(workspace)%alignof(Workspace))
        return Status::invalid;
    std::optional<NativeSawCapture::LayerSelfRead> admission;
    auto admitted=capture.prepare_layer_self_read(owner,seq,old,layout,layer,admission);
    if (admitted!=Status::ok) return admitted;
    std::optional<long_g64::TiledRead> reader;
    if (long_g64::TiledRead::make(8,64*1024,reader)!=Status::ok) return Status::invalid;
    auto stream=reinterpret_cast<hipStream_t>(const_cast<void*>(owner.stream));
    int device=-1;
    hipStreamCaptureStatus mode{};
    const auto current=[&] {
        return hipGetDevice(&device)==hipSuccess && device==owner.device &&
               hipStreamIsCapturing(stream,&mode)==hipSuccess && mode==hipStreamCaptureStatusNone;
    };
    Span packed{},row{},temp{};
    auto* work=static_cast<Workspace*>(workspace);
    if (!current() || !bind_device(arena,arena_bytes,device,true,packed) ||
        !bind_device(native_query,sizeof(work->detached),device,false,row) ||
        !bind_device(workspace,bytes,device,true,temp) || !disjoint(packed,row) ||
        !disjoint(packed,temp) || !disjoint(row,temp))
        return Status::invalid;
    auto result=hipMemsetAsync(work->states,0,sizeof(work->states),stream);
    SawStaged512Read ready{};
    if (result==hipSuccess) {
        admitted=enqueue_native_saw_batched_layer(capture,owner,layout,*reader,*admission,
            layer,pos,map_flat,&packed,work->states,native_query,&work->decode,ready.physical_batches);
    }
    const auto end=static_cast<unsigned>(pos+1);
    if (result==hipSuccess && admitted==Status::ok)
        result=enqueue_native_saw_batched_normalize(work->states,end,work->detached,stream);
    std::array<dm::Summary,16> statuses{};
    ready.pre_gate.fill(std::numeric_limits<float>::quiet_NaN());
    if (result==hipSuccess && admitted==Status::ok)
        result=hipMemcpyAsync(statuses.data(),work->states,sizeof(work->states),hipMemcpyDeviceToHost,stream);
    if (result==hipSuccess && admitted==Status::ok)
        result=hipMemcpyAsync(ready.pre_gate.data(),work->detached,sizeof(work->detached),
                              hipMemcpyDeviceToHost,stream);
    drain(stream);
    if (result!=hipSuccess) return Status::invalid;
    if (admitted!=Status::ok) return admitted;
    if (!current() || capture.validate_layer_self_read(owner,layout,*admission,layer)!=Status::ok)
        return Status::stale;
    // A flat arena has no paging gaps; extra batches here would signal a
    // different map rather than a correctness/throughput observation.
    if (ready.physical_batches!=2*((end+saw_batch_rows-1)/saw_batch_rows) ||
        !std::all_of(ready.pre_gate.begin(),ready.pre_gate.end(),[](float v){return std::isfinite(v);}))
        return Status::invalid;
    for (const auto& s:statuses)
        if (s.error || s.next!=end || !(s.mass>0.) || !std::isfinite(s.mass) || !std::isfinite(s.max))
            return Status::invalid;
    out=ready;
    return Status::ok;
}
} // namespace herd::kv::p1
