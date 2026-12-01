// Independent synthetic device candidate, not a serving/link target.
#include "native_saw_resident_gate.hpp"
#include "long_g64_key_order_fixture.hpp"
#include "long_g64_hip_tile.hpp"
#include "native_saw_device_merge_kernel.hpp"
#include "saw/fine_key_gpu.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace p=herd::kv::p1;
namespace g=herd::kv::long_g64;
namespace f=g::key_order_fixture;
namespace sg=herd::saw::gpu;
using herd::kv::Status;
using herd::saw::diagnostic::PolyQ8ValueHead;
#ifndef HERD_SAW_DEVICE_WITNESS_TILE_ROWS
#define HERD_SAW_DEVICE_WITNESS_TILE_ROWS 2
#endif
constexpr auto width=g::Layout::channels,
    tile_rows=std::size_t{HERD_SAW_DEVICE_WITNESS_TILE_ROWS},
    row_count=tile_rows+1;
static_assert(tile_rows==2 || tile_rows==8);
constexpr int layer=tile_rows==8 ? 39 : f::layer;
constexpr std::array<std::array<int,9>,2> wide_scores{{
    {{-2,-1,0,1,2,3,4,-3,5}}, {{3,-2,0,2,-1,1,-3,4,-4}}
}};
static int value_code(std::size_t h,std::size_t r,std::size_t c) {
    return (h ? -1 : 1)*(8*static_cast<int>(r)-32)+static_cast<int>(c/32+c%3)-3;
}
static auto key_for(std::size_t h,std::size_t r) {
    if constexpr (tile_rows==2) return f::packed_key(h,r);
    std::array<std::uint8_t,g::Layout::g64_codes> out{};
    const auto a=static_cast<unsigned>(wide_scores[h][r]) & 15u;
    const auto b=static_cast<unsigned>(h ? -wide_scores[h][r] : wide_scores[h][r]) & 15u;
    std::fill_n(out.begin(),8,static_cast<std::uint8_t>(a | (b<<4)));
    return out;
}
static auto value_for(std::size_t h,std::size_t r) {
    if constexpr (tile_rows==2) return f::packed_value(h,r);
    std::array<std::int8_t,g::Layout::q8_codes> out{};
    for(std::size_t c=0;c<out.size();++c) out[c]=static_cast<std::int8_t>(value_code(h,r,c));
    return out;
}
static double expected(std::size_t h,std::size_t end,std::size_t c,bool swap_boundary=false) {
    if constexpr (tile_rows==2) return f::expected_result(h,end,c);
    double mass=0., weighted=0.;
    for (std::size_t i=0;i<end;++i) {
        const auto r=swap_boundary && i>=tile_rows-1 ? 2*tile_rows-1-i : i;
        // Walsh inverse of the signed code pattern gives K[h]=4*score;
        // f::query()[h]=4, and softmax scales the dot by sqrt(256)=16.
        const double w=std::exp(static_cast<double>(wide_scores[h][r]));
        constexpr int exponent[]{0,1,-1};
        weighted+=w*std::ldexp(static_cast<double>(value_code(h,r,c)),exponent[(r+2*h+c/32)%3]);
        mass+=w;
    }
    return weighted/mass;
}
#define CHECK(x) do { if (!(x)) throw std::logic_error(#x); } while (false)

using p::device_merge::Summary;
using p::device_merge::merge_tile;
using p::device_merge::normalize_candidate;

static void check(hipError_t e) { if (e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
static void retire(hipError_t e) noexcept {
    if (e!=hipSuccess) {
        std::fprintf(stderr,"SAW device lifetime unproved: %s\n",hipGetErrorString(e));
        std::_Exit(1);
    }
}
struct Stream {
    hipStream_t ptr=nullptr;
    Stream(){check(hipStreamCreateWithFlags(&ptr,hipStreamNonBlocking));}
    Stream(const Stream&)=delete;
    ~Stream(){retire(hipStreamSynchronize(ptr));retire(hipStreamDestroy(ptr));}
};
struct Buffer {
    hipStream_t s;
    void* ptr=nullptr;
    std::size_t bytes;
    Buffer(Stream& stream,std::size_t n):s(stream.ptr),bytes(n){check(hipMalloc(&ptr,n));}
    Buffer(const Buffer&)=delete;
    ~Buffer(){retire(hipStreamSynchronize(s));retire(hipFree(ptr));}
    p::ShadowRange range()const noexcept{return {reinterpret_cast<std::uintptr_t>(ptr),bytes};}
};

using Tiles=std::array<g::ReadTile,2>;
using Views=std::optional<g::TiledRead::PreparedView>;
constexpr g::Layout::Plane planes[]{g::Layout::Plane::key_codes,g::Layout::Plane::key_scales,
    g::Layout::Plane::value_codes,g::Layout::Plane::value_scales};
static g::ReadTile descriptor(const g::Layout& layout,int layer,std::size_t h,herd::kv::Range r) {
    g::ReadTile t{layer,h,r,{}};
    for (std::size_t i=0;i<4;++i)
        CHECK(layout.slice(layer,h,planes[i],r,t.planes[i])==Status::ok);
    return t;
}
// Independent address oracle for the synthetic layer-39 fixture. Write the
// bytes here rather than using the same slice builder as the device reader.
static g::ReadTile fixture_addresses(std::size_t capacity,std::size_t h,herd::kv::Range r) {
    constexpr std::array<std::size_t,4> strides{128,8,512,32}, widths{128,8,256,16};
    const auto base=9*capacity*816;
    const std::array<std::size_t,4> plane_base{
        base+h*capacity*136,base+h*capacity*136+capacity*128,
        base+capacity*272+h*256,base+capacity*784+h*16};
    g::ReadTile tile{39,h,r,{}};
    const auto first=static_cast<std::size_t>(r.first), n=static_cast<std::size_t>(r.count);
    for (std::size_t i=0;i<4;++i)
        tile.planes[i]={plane_base[i]+first*strides[i],strides[i],widths[i],n,
                        (n-1)*strides[i]+widths[i]};
    return tile;
}
template<class T,std::size_t N>
static void upload(std::byte* arena,g::Layout::Slice s,const std::array<T,N>& a) {
    CHECK(s.row_bytes==sizeof(a));
    check(hipMemcpy(arena+s.offset,a.data(),sizeof(a),hipMemcpyHostToDevice));
}
static void report(p::ResidentShadowGate& gate,const p::ResidentBinding& binding,
                   std::uint64_t first,std::uint64_t n,p::ShadowRange k,p::ShadowRange v) {
    CHECK(gate.begin(binding,first,n)==Status::ok);
    k.bytes=v.bytes=n*p::NativeSawCapture::width*sizeof(float);
    for(int layer=3;layer<40;layer+=4) for(std::size_t h=0;h<2;++h) {
        const auto d=descriptor(gate.layout(),layer,h,{first,n});
        CHECK(gate.note({binding,layer,h,d.rows,k,v,d.planes,true})==Status::ok);
    }
}

// Geometry-only authorization. The witness below owns the fixture buffers
// and never substitutes this walk for proof of actual device completion.
static Status collect(const p::ResidentShadowGate& gate,const p::ResidentBinding& current,
    const g::TiledRead& planner,const Views* prepared,std::size_t h,unsigned end,
    Tiles& out,std::size_t& used) {
    used=0;
    if (prepared && !prepared->has_value()) return Status::stale;
    return gate.visit_tiles(current,planner,prepared ? &**prepared : nullptr,layer,
        tile_rows==8 ? 8*h+7 : 8*h,end-1,[&](const auto&,const g::ReadTile& tile) {
            if (used==out.size()) return Status::limit;
            out[used++]=tile;
            return Status::ok;
        });
}
static bool exact(const Tiles& a,const Tiles& b,std::size_t n) {
    for (std::size_t i=0;i<n;++i) {
        if (a[i].layer!=b[i].layer || a[i].kv_head!=b[i].kv_head ||
            a[i].rows.first!=b[i].rows.first || a[i].rows.count!=b[i].rows.count) return false;
        for (std::size_t j=0;j<4;++j) {
            auto x=a[i].planes[j],y=b[i].planes[j];
            if (x.offset!=y.offset || x.stride!=y.stride || x.row_bytes!=y.row_bytes ||
                x.count!=y.count || x.extent!=y.extent) return false;
        }
    }
    return true;
}

enum class Fault { none, bad_v, stale };
static void fixture(Fault fault) {
    std::optional<g::Layout> layout;
    std::optional<g::TiledRead> planner;
    CHECK(g::Layout::make(g::Layout::min_rows,SIZE_MAX,layout)==Status::ok);
    CHECK(g::TiledRead::make(tile_rows,SIZE_MAX,planner)==Status::ok);
    Stream stream;
    g::HipTileScratch planned_tile{};
    CHECK(g::hip_tile_scratch(tile_rows,planned_tile)==Status::ok);
    // Overallocate the checked tile slot to the resident planner's existing
    // bound, but the device path uses only half-K and decoder status.
    Buffer arena(stream,layout->arena_bytes()), pack(stream,p::ResidentShadowGate::encoder_bytes),
           tile(stream,planned_tile.bytes), shadow(stream,sizeof(Summary)), query(stream,width*sizeof(float)),
           previous(stream,width*sizeof(float)), candidate(stream,width*sizeof(float)),
           source_k(stream,tile_rows*p::NativeSawCapture::width*sizeof(float)),
           source_v(stream,tile_rows*p::NativeSawCapture::width*sizeof(float));
    CHECK(previous.ptr!=candidate.ptr);
    int device=-1,owner_id=0;
    check(hipGetDevice(&device));
    hipStreamCaptureStatus capture{};
    check(hipStreamIsCapturing(stream.ptr,&capture));
    CHECK(capture==hipStreamCaptureStatusNone);
    const p::ResidentBinding binding{{&owner_id,stream.ptr,device},{1,2,0},3,
        arena.range(),pack.range(),tile.range()};
    p::ResidentShadowGate gate(*layout,binding,tile_rows,arena.bytes,pack.bytes+tile.bytes);
    CHECK(gate.ready());
    auto* a=static_cast<std::byte*>(arena.ptr);
    std::array<std::uint16_t,g::Layout::g64_scales/2> kscale{};
    kscale.fill(0x3c00);
    // The private last row is written only beyond the committed frontier.
    for (std::uint64_t r=0;r<row_count;++r) {
        for (std::size_t h=0;h<2;++h) {
            const auto t=tile_rows==8 ? fixture_addresses(layout->rows(),h,{r,1})
                                      : descriptor(*layout,layer,h,{r,1});
            auto value=value_for(h,r);
            if (fault==Fault::bad_v && r==tile_rows) value.back()=-128;
            upload(a,t.planes[0],key_for(h,r));
            upload(a,t.planes[1],kscale);
            upload(a,t.planes[2],value);
            upload(a,t.planes[3],f::packed_value_scales(h,r));
        }
        if (r+1==tile_rows) {
            report(gate,binding,0,tile_rows,source_k.range(),source_v.range());
            CHECK(gate.accept(binding,{binding.owner,binding.seq,tile_rows,true})==Status::ok);
        }
    }
    report(gate,binding,tile_rows,1,source_k.range(),source_v.range());
    Views prepared;
    CHECK(gate.prepare(binding,prepared)==Status::ok);
    const auto q=f::query();
    check(hipMemcpy(query.ptr,q.data(),sizeof(q),hipMemcpyHostToDevice));
    auto* d_state=static_cast<Summary*>(shadow.ptr);
    auto* d_query=static_cast<const float*>(query.ptr);
    auto* half_k=static_cast<std::uint16_t*>(tile.ptr);
    auto* statuses=reinterpret_cast<sg::Status*>(static_cast<std::byte*>(tile.ptr)+planned_tile.k_status);
    g::TiledVector sentinel{}, observed{}, before{};
    sentinel.fill(-517.f);

    const auto trial=[&](std::size_t h,const Views* access,unsigned end,Fault flaw) {
        auto current=binding;
        const auto captured_epoch=gate.epoch();
        Tiles views{}, latter{};
        std::size_t n=0, m=0;
        CHECK(collect(gate,current,*planner,access,h,end,views,n)==Status::ok &&
              n==(end+tile_rows-1)/tile_rows);
        for (std::size_t i=0;i<n;++i) {
            const auto first=i*tile_rows;
            CHECK(views[i].rows.first==first &&
                  views[i].rows.count==std::min(tile_rows,end-first) &&
                  views[i].layer==layer && views[i].kv_head==h);
        }
        if constexpr (tile_rows==8) {
            Tiles independent{};
            for (std::size_t i=0;i<n;++i) {
                const auto first=i*tile_rows;
                independent[i]=fixture_addresses(layout->rows(),h,{first,std::min(tile_rows,end-first)});
            }
            CHECK(exact(views,independent,n));
        }
        // Active handle initially names old buffer, never a kernel argument.
        void* published=previous.ptr;
        Summary zero{};
        check(hipMemcpy(previous.ptr,sentinel.data(),sizeof(sentinel),hipMemcpyHostToDevice));
        check(hipMemcpy(candidate.ptr,sentinel.data(),sizeof(sentinel),hipMemcpyHostToDevice));
        check(hipMemcpy(d_state,&zero,sizeof(zero),hipMemcpyHostToDevice));
        hipError_t submit=hipSuccess;
        for (std::size_t i=0;i<n && submit==hipSuccess;++i) {
            const auto& t=views[i];
            CHECK(g::canonical_tile(*layout,t,planned_tile)==Status::ok);
            const auto rows=t.rows.count;
            const sg::ConstFineKeyRows key{reinterpret_cast<const std::uint8_t*>(a+t.planes[0].offset),
                reinterpret_cast<const std::uint16_t*>(a+t.planes[1].offset),rows};
            const PolyQ8ValueHead value{reinterpret_cast<const std::int8_t*>(a+t.planes[2].offset),
                reinterpret_cast<const std::uint16_t*>(a+t.planes[3].offset),
                t.planes[2].stride,t.planes[3].stride/sizeof(std::uint16_t),rows};
            submit=sg::decode_fine_key_g64_native_f16(key,0,rows,half_k,width,statuses,stream.ptr);
            if (submit==hipSuccess) {
                hipLaunchKernelGGL((merge_tile<tile_rows>),dim3(1),dim3(width),0,stream.ptr,d_state,d_query,
                    half_k,statuses,value,t.rows.first,static_cast<unsigned>(rows),end);
                submit=hipGetLastError();
            }
        }
        if (submit==hipSuccess) {
            hipLaunchKernelGGL(normalize_candidate,dim3(1),dim3(width),0,stream.ptr,
                               d_state,end,static_cast<float*>(candidate.ptr));
            submit=hipGetLastError();
        }
        retire(hipStreamSynchronize(stream.ptr)); // Unknown completion => no unwinding/free.
        check(submit);
        struct Receipt { std::uint64_t next; int error; } receipt{};
        auto* bytes=static_cast<std::byte*>(shadow.ptr);
        check(hipMemcpy(&receipt.next,bytes+offsetof(Summary,next),sizeof(receipt.next),hipMemcpyDeviceToHost));
        check(hipMemcpy(&receipt.error,bytes+offsetof(Summary,error),sizeof(receipt.error),hipMemcpyDeviceToHost));
        check(hipGetDevice(&current.owner.device));
        check(hipStreamIsCapturing(stream.ptr,&capture));
        CHECK(capture==hipStreamCaptureStatusNone);
        if (flaw==Fault::stale) ++current.layout_generation;
        const bool authorized=gate.epoch()==captured_epoch &&
            collect(gate,current,*planner,access,h,end,latter,m)==Status::ok &&
            n==m && exact(views,latter,n);
        // Commit the handle, never copy data over the old authoritative buffer.
        if (!receipt.error && receipt.next==end && authorized) published=candidate.ptr;
        check(hipMemcpy(observed.data(),published,sizeof(observed),hipMemcpyDeviceToHost));
        check(hipMemcpy(before.data(),previous.ptr,sizeof(before),hipMemcpyDeviceToHost));
        CHECK(before==sentinel);
        if (flaw==Fault::none) {
            CHECK(published==candidate.ptr);
            for (std::size_t c=0;c<width;++c) {
                const double reference=expected(h,end,c);
                const float rounded=static_cast<float>(reference);
                const double spacing=std::max(
                    static_cast<double>(std::nextafter(rounded,INFINITY))-rounded,
                    rounded-static_cast<double>(std::nextafter(rounded,-INFINITY)));
                const double bound=tile_rows==8 ? 0.5*spacing+1.e-11 : 3.e-6;
                CHECK(std::fabs(observed[c]-reference)<=bound);
            }
            if constexpr (tile_rows==8) {
                // Swapping the boundary pair is invisible at the full
                // frontier; the prefix must actually discriminate it.
                if (end==tile_rows)
                    CHECK(std::fabs(observed[0]-expected(h,end,0,true))>0.25);
                else CHECK(std::fabs(expected(h,end,0)-expected(h,end,0,true))<1.e-12);
            }
        } else {
            CHECK(published==previous.ptr && observed==sentinel);
            if (flaw==Fault::bad_v) CHECK(receipt.error && receipt.next==tile_rows);
            else CHECK(!receipt.error && receipt.next==end && !authorized);
        }
    };
    for (std::size_t h=0;h<2;++h) {
        trial(h,nullptr,tile_rows,Fault::none);
        trial(h,&prepared,row_count,fault);
    }
    if (fault==Fault::none) {
        CHECK(gate.accept(binding,{binding.owner,binding.seq,row_count,true})==Status::ok);
        for (std::size_t h=0;h<2;++h) trial(h,nullptr,row_count,Fault::none);
    }
}

int main() try {
    fixture(Fault::none);
    fixture(Fault::bad_v);
    fixture(Fault::stale);
    std::cout << "P1_SAW_ALL_DEVICE_MERGE_HIP_WITNESS PASS rows=" << row_count
              << " tile=" << tile_rows << " kv_heads=2\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"P1_SAW_ALL_DEVICE_MERGE_HIP_WITNESS FAIL "<<e.what()<<'\n';
    return 1;
}
