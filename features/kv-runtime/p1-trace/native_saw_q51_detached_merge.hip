#include "native_saw_q51_detached_merge.hpp"
#include "native_saw_device_merge_kernel.hpp"
#include "long_g64_hip_tile.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace herd::kv::p1 {
namespace {
namespace g=long_g64;
namespace dm=device_merge;
namespace sg=herd::saw::gpu;

constexpr unsigned tile_rows=8, prefix48=48, prefix52=52;
constexpr auto width=g::Layout::channels;
struct Workspace {
    dm::Summary state;
    float query[width], early[width], late[width];
    std::uint16_t half_keys[tile_rows*width];
    sg::Status statuses[tile_rows];
};

bool exact_allocation(const void* p,std::size_t bytes,int device) noexcept {
    hipPointerAttribute_t attr{};
    void* base=nullptr;
    std::size_t n=0;
    return p && bytes && hipPointerGetAttributes(&attr,p)==hipSuccess &&
           attr.type==hipMemoryTypeDevice && !attr.isManaged && attr.device==device &&
           hipMemGetAddressRange(&base,&n,const_cast<void*>(p))==hipSuccess &&
           base==p && n>=bytes;
}
bool current(NativeCaptureOwner owner,hipStream_t stream) noexcept {
    int device=-1;
    hipStreamCaptureStatus mode{};
    return owner.engine && stream && hipGetDevice(&device)==hipSuccess && device==owner.device &&
           hipStreamIsCapturing(stream,&mode)==hipSuccess && mode==hipStreamCaptureStatusNone;
}
void drain(hipStream_t stream) noexcept {
    if (hipStreamSynchronize(stream)==hipSuccess) return;
    std::fputs("SAW detached q51 merge: owner stream retirement unknown\n",stderr);
    std::_Exit(1);
}
bool finite(const g::TiledVector& xs) noexcept {
    return std::all_of(xs.begin(),xs.end(),[](float x){return std::isfinite(x);});
}
} // namespace

Status merge_q51_detached(const g::Layout& layout,const void* arena,std::size_t arena_bytes,
        NativeCaptureOwner owner,Epoch epoch,const std::array<g::ReadTile,7>& tiles,
        const g::TiledVector& q15,Q51DetachedOutputs& out) noexcept {
    auto stream=reinterpret_cast<hipStream_t>(const_cast<void*>(owner.stream));
    if (epoch.committed!=prefix52 || !epoch.layout_generation || !epoch.revision)
        return Status::stale;
    if (!finite(q15) || layout.rows()!=g::Layout::min_rows || arena_bytes!=layout.arena_bytes() ||
        !current(owner,stream) || !exact_allocation(arena,arena_bytes,owner.device))
        return Status::invalid;
    g::HipTileScratch plan{};
    if (g::hip_tile_scratch(tile_rows,plan)!=Status::ok) return Status::invalid;
    for (std::size_t i=0;i<tiles.size();++i) {
        const auto& t=tiles[i];
        const auto first=i*tile_rows;
        if (t.layer!=39 || t.kv_head!=1 || t.rows.first!=first ||
            t.rows.count!=std::min<std::size_t>(tile_rows,prefix52-first) ||
            g::canonical_tile(layout,t,plan)!=Status::ok)
            return Status::invalid;
        for (const auto& p:t.planes)
            if (p.offset>arena_bytes || p.extent>arena_bytes-p.offset) return Status::invalid;
    }

    void* raw=nullptr;
    if (hipMalloc(&raw,sizeof(Workspace))!=hipSuccess) return Status::invalid;
    auto* ws=static_cast<Workspace*>(raw);
    auto* bytes=static_cast<const std::byte*>(arena);
    Q51DetachedOutputs staged{};
    dm::Summary cut{},terminal{};
    auto result=hipMemsetAsync(&ws->state,0,sizeof(ws->state),stream);
    if (result==hipSuccess)
        result=hipMemcpyAsync(ws->query,q15.data(),sizeof(ws->query),hipMemcpyHostToDevice,stream);

    auto checkpoint=[&](unsigned end,float* src,g::TiledVector& dst,dm::Summary& receipt) {
        hipLaunchKernelGGL(dm::normalize_candidate,dim3(1),dim3(width),0,stream,&ws->state,end,src);
        result=hipGetLastError();
        if (result==hipSuccess)
            result=hipMemcpyAsync(dst.data(),src,sizeof(*src)*width,hipMemcpyDeviceToHost,stream);
        if (result==hipSuccess)
            result=hipMemcpyAsync(&receipt,&ws->state,sizeof(receipt),hipMemcpyDeviceToHost,stream);
    };
    for (const auto& t:tiles) {
        if (result!=hipSuccess) break;
        const auto n=t.rows.count;
        const sg::ConstFineKeyRows key{
            reinterpret_cast<const std::uint8_t*>(bytes+t.planes[0].offset),
            reinterpret_cast<const std::uint16_t*>(bytes+t.planes[1].offset),n};
        const dm::PolyQ8ValueHead val{
            reinterpret_cast<const std::int8_t*>(bytes+t.planes[2].offset),
            reinterpret_cast<const std::uint16_t*>(bytes+t.planes[3].offset),
            t.planes[2].stride,t.planes[3].stride/sizeof(std::uint16_t),n};
        result=sg::decode_fine_key_g64_native_f16(key,0,n,ws->half_keys,width,ws->statuses,stream);
        if (result!=hipSuccess) break;
        hipLaunchKernelGGL((dm::merge_tile<tile_rows>),dim3(1),dim3(width),0,stream,
                           &ws->state,ws->query,ws->half_keys,ws->statuses,val,
                           t.rows.first,static_cast<unsigned>(n),prefix52);
        result=hipGetLastError();
        if (result==hipSuccess && t.rows.first+n==prefix48)
            checkpoint(prefix48,ws->early,staged.prefix48,cut);
    }
    if (result==hipSuccess) checkpoint(prefix52,ws->late,staged.prefix52,terminal);
    // Even a partial failed launch can have pending copies into locals.
    drain(stream);
    const auto released=hipFree(raw);
    if (result!=hipSuccess || released!=hipSuccess || !current(owner,stream) ||
        cut.error || terminal.error || cut.next!=prefix48 || terminal.next!=prefix52 ||
        !(cut.mass>0. && std::isfinite(cut.mass) && std::isfinite(cut.max)) ||
        !(terminal.mass>0. && std::isfinite(terminal.mass) && std::isfinite(terminal.max)) ||
        !finite(staged.prefix48) || !finite(staged.prefix52))
        return Status::invalid;
    out=staged;
    return Status::ok;
}
} // namespace herd::kv::p1
