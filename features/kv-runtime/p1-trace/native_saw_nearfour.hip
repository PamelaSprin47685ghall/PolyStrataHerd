#include "native_saw_nearfour.hpp"

#include "saw/value_precision_hip.hpp"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace herd::kv::p1::nearfour {
namespace {

using long_g64::Layout;
constexpr unsigned width=256, per_group=8, groups=2, queries=per_group*groups;
constexpr std::size_t row_bytes=queries*width*sizeof(float);
constexpr unsigned div_up(unsigned n) noexcept { return (n+partition_rows-1)/partition_rows; }

struct Group {
    const std::uint8_t* kc;
    const std::uint16_t* ks;
    saw::diagnostic::PolyQ8ValueHead value;
};
struct Inputs {
    Group group[groups];
};
struct Head {
    double maximum, mass, weighted[width];
};
struct Segment {
    unsigned first, end; // end 0 means unhealthy/unwritten
    Head heads[per_group];
};
struct Receipt { unsigned end[queries]; };

__global__ void partial(Inputs input,const float* query,unsigned prefix,Segment* segments) {
    const unsigned c=threadIdx.x, g=blockIdx.y, j=blockIdx.x;
    const unsigned start=j*partition_rows;
    const unsigned end=(prefix-start<partition_rows) ? prefix : start+partition_rows;
    const Group src=input.group[g];
    auto& segment=segments[g*gridDim.x+j];

    __shared__ int nibble[width];
    __shared__ double dot[per_group][width];
    __shared__ double max_score[per_group],mass[per_group],a[per_group],b[per_group];
    double accum[per_group]{}, q[per_group]{};
    if (c==0) { segment.first=start; segment.end=0; }
    if (c<per_group) { mass[c]=0.; max_score[c]=0.; }
    unsigned bad=0;
    #pragma unroll
    for (unsigned h=0;h<per_group;++h) {
        q[h]=query[(g*per_group+h)*width+c];
        bad|=!isfinite(q[h]);
    }
    if (__syncthreads_or(bad)) return;
    for (unsigned r=start;r<end;++r) {
        const auto b8=src.kc[r*128+c/2];
        const int packed=(b8>>((c&1u)*4u))&15;
        const int code=packed<8 ? packed : packed-16;
        const auto scale=src.ks[r*4+c/64];
        const auto v=saw::diagnostic::load_poly_q8_value(src.value,r,c);
        nibble[c]=code;
        if (__syncthreads_or(code==-8 || !scale || scale>=0x7c00u ||
                             !v.valid || !isfinite(v.value))) return;
        // Integer parity form of the pinned inverse Walsh-Hadamard. All
        // 16 terms share one binary16 scale; float multiply/quarter is
        // exact for the bounded integer sum before the mandatory RNE cast.
        int s=0;
        const unsigned base=c&~15u;
        #pragma unroll
        for (unsigned i=0;i<16;++i)
            s+=(__popc((c&15u)&i)&1u) ? -nibble[base+i] : nibble[base+i];
        const auto half=__float2half_rn(static_cast<float>(s)*__half2float(__ushort_as_half(scale))*.25f);
        const double k=__half2float(half);
        #pragma unroll
        for (unsigned h=0;h<per_group;++h) dot[h][c]=q[h]*k;
        if (__syncthreads_or(!isfinite(k))) return;
        for (unsigned d=width/2;d;d/=2) {
            if (c<d) {
                #pragma unroll
                for (unsigned h=0;h<per_group;++h) dot[h][c]+=dot[h][c+d];
            }
            __syncthreads();
        }
        if (c<per_group) {
            const double score=dot[c][0]/16.;
            const double m=mass[c] ? fmax(score,max_score[c]) : score;
            a[c]=mass[c] ? exp(max_score[c]-m) : 0.;
            b[c]=exp(score-m);
            mass[c]=mass[c]*a[c]+b[c];
            max_score[c]=m;
        }
        __syncthreads();
        #pragma unroll
        for (unsigned h=0;h<per_group;++h) accum[h]=accum[h]*a[h]+v.value*b[h];
        __syncthreads();
    }
    #pragma unroll
    for (unsigned h=0;h<per_group;++h) segment.heads[h].weighted[c]=accum[h];
    if (c<per_group) {
        segment.heads[c].maximum=max_score[c];
        segment.heads[c].mass=mass[c];
    }
    __syncthreads();
    if (c==0) segment.end=end;
}

__global__ void join(const Segment* segments,unsigned count,unsigned prefix,float* out,Receipt* receipt) {
    const unsigned c=threadIdx.x, q=blockIdx.x;
    const auto start=segments+(q/per_group)*count;
    const unsigned h=q%per_group;
    __shared__ unsigned bad;
    __shared__ double m,total,a,b;
    double value=0.;
    if (c==0) { bad=0; total=0.; m=0.; receipt->end[q]=0; }
    for (unsigned i=0;i<count;++i) {
        const auto& seg=start[i];
        const auto& s=seg.heads[h];
        if (c==0) {
            const unsigned first=i*partition_rows;
            const unsigned end=(prefix-first<partition_rows) ? prefix : first+partition_rows;
            if (seg.first!=first || seg.end!=end || !isfinite(s.maximum) ||
                !isfinite(s.mass) || s.mass<=0.) bad=1;
            else {
                const double next=total ? fmax(m,s.maximum) : s.maximum;
                a=total ? exp(m-next) : 0.;
                b=exp(s.maximum-next);
                total=total*a+s.mass*b;
                m=next;
            }
        }
        __syncthreads();
        if (bad) return;
        value=value*a+s.weighted[c]*b;
        __syncthreads();
    }
    const double result=value/total;
    if (!isfinite(result) || fabs(result)>std::numeric_limits<float>::max()) atomicOr(&bad,1u);
    __syncthreads();
    if (bad) return;
    out[q*width+c]=static_cast<float>(result);
    __syncthreads();
    if (c==0) receipt->end[q]=prefix;
}

bool device_span(const void* p,std::size_t n,int device) noexcept {
    hipPointerAttribute_t attr{};
    void* base=nullptr;
    std::size_t length=0;
    if (!p || hipPointerGetAttributes(&attr,p)!=hipSuccess || attr.type!=hipMemoryTypeDevice ||
        attr.isManaged || attr.device!=device ||
        hipMemGetAddressRange(&base,&length,const_cast<void*>(p))!=hipSuccess || !base)
        return false;
    const auto first=reinterpret_cast<std::uintptr_t>(p);
    const auto begin=reinterpret_cast<std::uintptr_t>(base);
    return first>=begin && first-begin<=length && n<=length-(first-begin);
}
bool overlap(const void* a,std::size_t n,const void* b,std::size_t m) noexcept {
    const auto x=reinterpret_cast<std::uintptr_t>(a),y=reinterpret_cast<std::uintptr_t>(b);
    return x<=y ? y-x<n : x-y<m;
}
void drain(hipStream_t stream) noexcept {
    if (hipStreamSynchronize(stream)==hipSuccess) return;
    std::fputs("SAW nearfour: unknown stream retirement\n",stderr);
    std::_Exit(1);
}
constexpr std::array<Layout::Plane,4> planes{
    Layout::Plane::key_codes,Layout::Plane::key_scales,
    Layout::Plane::value_codes,Layout::Plane::value_scales};
bool equal(Layout::Slice a,Layout::Slice b) noexcept {
    return a.offset==b.offset && a.stride==b.stride && a.row_bytes==b.row_bytes &&
           a.count==b.count && a.extent==b.extent;
}
} // namespace

std::size_t workspace_bytes(unsigned prefix) noexcept {
    return prefix && prefix<=max_prefix ?
        sizeof(Segment)*groups*div_up(prefix)+sizeof(Receipt) : 0;
}

Status submit(const NativeSawCapture& capture,NativeCaptureOwner owner,const Layout& layout,
              const NativeSawCapture::LayerSelfRead& view,int layer,unsigned position,
              const void* arena,std::size_t arena_bytes,const float* q,float* out,
              void* workspace,std::size_t bytes) noexcept {
    static_assert(Layout::channels==width && Layout::kv_heads==groups &&
                  long_g64::TiledRead::query_heads==queries);
    if (position>=max_prefix || layout.rows()!=Layout::min_rows || arena_bytes!=layout.arena_bytes())
        return Status::unsupported;
    const unsigned p=position+1, parts=div_up(p);
    const auto required=workspace_bytes(p);
    const auto stream=reinterpret_cast<hipStream_t>(const_cast<void*>(owner.stream));
    int device=-1;
    hipStreamCaptureStatus mode{};
    if (!owner.engine || !stream || hipGetDevice(&device)!=hipSuccess || device!=owner.device ||
        hipStreamIsCapturing(stream,&mode)!=hipSuccess || mode!=hipStreamCaptureStatusNone ||
        bytes<required || reinterpret_cast<std::uintptr_t>(workspace)%alignof(Segment) ||
        reinterpret_cast<std::uintptr_t>(q)%alignof(float) ||
        reinterpret_cast<std::uintptr_t>(out)%alignof(float) ||
        reinterpret_cast<std::uintptr_t>(arena)%alignof(std::uint16_t))
        return Status::invalid;
    const std::array<const void*,4> buffers{arena,q,out,workspace};
    const std::array<std::size_t,4> extent{arena_bytes,row_bytes,row_bytes,required};
    for (unsigned i=0;i<buffers.size();++i) {
        if (!device_span(buffers[i],extent[i],device)) return Status::invalid;
        for (unsigned j=0;j<i;++j)
            if (overlap(buffers[i],extent[i],buffers[j],extent[j])) return Status::invalid;
    }
    std::optional<long_g64::TiledRead> reader;
    auto status=long_g64::TiledRead::make(partition_rows,SIZE_MAX,reader);
    if (status!=Status::ok) return status;
    std::optional<NativeSawCapture::LayerSelfRead> singleton;
    std::uint64_t lease_id=0;
    status=capture.prepare_exact_layer_self_read(owner,capture.ledger().seq(),capture.ledger().epoch(),
                                                layout,layer,{position,1},singleton,lease_id);
    if (status!=Status::ok) return status;
    if (!singleton || !lease_id) return Status::invalid;
    Inputs input{};
    const auto* a=static_cast<const std::byte*>(arena);
    for (unsigned h=0;h<groups;++h) {
        std::array<Layout::Slice,4> so{};
        for (unsigned k=0;k<planes.size();++k) {
            status=layout.slice(layer,h,planes[k],{0,p},so[k]);
            if (status!=Status::ok) return status;
        }
        unsigned next=0;
        status=capture.visit_layer_self_read(owner,layout,*reader,view,layer,h*per_group,position,
            [&](const long_g64::ReadTile& t) noexcept {
                const auto n=std::min<unsigned>(partition_rows,p-next);
                if (!n || t.layer!=layer || t.kv_head!=h || t.rows.first!=next || t.rows.count!=n)
                    return Status::invalid;
                for (unsigned k=0;k<planes.size();++k) {
                    const auto& s=so[k];
                    const Layout::Slice want{s.offset+s.stride*next,s.stride,s.row_bytes,n,
                                             (n-1)*s.stride+s.row_bytes};
                    if (!equal(want,t.planes[k])) return Status::invalid;
                }
                next+=n;
                return Status::ok;
            });
        if (status!=Status::ok) return status;
        if (next!=p) return Status::invalid;
        // The packed key kernel only supports these exact flat strides.
        if (so[0].stride!=128 || so[1].stride!=8 || so[2].row_bytes!=256 ||
            so[3].row_bytes!=16 || (so[3].stride&1u)) return Status::unsupported;
        input.group[h]={reinterpret_cast<const std::uint8_t*>(a+so[0].offset),
                        reinterpret_cast<const std::uint16_t*>(a+so[1].offset),
                        {reinterpret_cast<const std::int8_t*>(a+so[2].offset),
                         reinterpret_cast<const std::uint16_t*>(a+so[3].offset),
                         so[2].stride,so[3].stride/sizeof(std::uint16_t),p}};
    }
    status=capture.validate_layer_self_read(owner,layout,view,layer);
    if (status!=Status::ok) return status;
    auto* s=static_cast<Segment*>(workspace);
    auto* device_receipt=reinterpret_cast<Receipt*>(s+groups*parts);
    Receipt receipt{};
    hipLaunchKernelGGL(partial,dim3(parts,groups),dim3(width),0,stream,input,q,p,s);
    auto result=hipGetLastError();
    if (result==hipSuccess) {
        hipLaunchKernelGGL(join,dim3(queries),dim3(width),0,stream,s,parts,p,out,device_receipt);
        result=hipGetLastError();
    }
    if (result==hipSuccess)
        result=hipMemcpyAsync(&receipt,device_receipt,sizeof(receipt),hipMemcpyDeviceToHost,stream);
    drain(stream);
    if (result!=hipSuccess ||
        !std::all_of(std::begin(receipt.end),std::end(receipt.end),[p](unsigned x){return x==p;}))
        return Status::invalid;
    return capture.validate_layer_self_read(owner,layout,view,layer);
}
} // namespace herd::kv::p1::nearfour
