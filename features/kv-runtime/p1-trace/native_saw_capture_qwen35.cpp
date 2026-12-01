#include "native_saw_capture_qwen35.hpp"
#include "saw/fine_key_gpu.hpp"
#include <strata/poly/kernels.hpp>
#include <hip/hip_runtime.h>

namespace herd::kv::p1 {
namespace {
namespace sg = herd::saw::gpu;
using strata::poly::Qwen35;
using long_g64::Layout;

bool native_geometry(Qwen35& q,std::size_t resident) noexcept {
    const auto& o=q.opt_;
    return static_cast<std::size_t>(q.max_context())==resident &&
        q.n_head_==16 && q.n_kv_==2 && q.head_dim_==256 &&
        q.n_layer_==40 && q.n_attn_==10 && q.n_gdn_==30 && q.n_vocab()==248320 &&
        q.blocks_.size()>=40 && q.sequences()==1 && !q.split_ && !q.next_ &&
        !q.draft_ && !q.recording_ && !q.rows_of_ && !q.fattn_ && !q.fdec_ &&
        q.images_.empty() && !q.kv_ring() && o.kv_format==strata::poly::KvFmt::kQ8_0 &&
        !o.batch && !o.graphs && !o.draft && o.window==1 && q.st_;
}

struct DeviceRange { const void* ptr; std::size_t bytes; };
bool range_checks(const std::array<DeviceRange,5>& rs,int device) noexcept {
    for (std::size_t i=0;i<rs.size();++i) {
        const auto& r=rs[i];
        if (!r.ptr) return false;
        const auto a=reinterpret_cast<std::uintptr_t>(r.ptr);
        if (a%alignof(float) || r.bytes>std::numeric_limits<std::uintptr_t>::max()-a) return false;
        hipPointerAttribute_t attr{};
        void* base=nullptr;
        std::size_t size=0;
        if (hipPointerGetAttributes(&attr,r.ptr)!=hipSuccess || attr.type!=hipMemoryTypeDevice ||
            attr.isManaged || attr.device!=device || hipMemGetAddressRange(&base,&size,const_cast<void*>(r.ptr))!=hipSuccess)
            return false;
        const auto b=reinterpret_cast<std::uintptr_t>(base);
        if (!base || a<b || a-b>size || r.bytes>size-(a-b)) return false;
        for (std::size_t j=0;j<i;++j) {
            const auto c=reinterpret_cast<std::uintptr_t>(rs[j].ptr);
            if (a<=c ? c-a<r.bytes : a-c<rs[j].bytes) return false;
        }
    }
    return true;
}

bool uncaptured(hipStream_t stream) noexcept {
    hipStreamCaptureStatus kind{};
    return stream && hipStreamIsCapturing(stream,&kind)==hipSuccess &&
           kind==hipStreamCaptureStatusNone;
}
} // namespace

static Status capture_view(Qwen35& q,const Qwen35::Block& block,SeqKey seq,int layer,
        std::int64_t pos,int count,NativeF32Capture& out,std::size_t resident) noexcept {
    if (!native_geometry(q,resident) || layer<3 || layer>=40 || layer%4!=3 ||
        &block!=&q.blocks_[static_cast<std::size_t>(layer)] || block.gdn ||
        !q.k_ || !q.v_ || pos<0 || count<1 || count>q.max_rows() || pos!=q.pos() ||
        static_cast<unsigned>(count)>NativeSawCapture::limit ||
        static_cast<std::uint64_t>(pos)>resident ||
        static_cast<unsigned>(count)>resident-static_cast<std::size_t>(pos))
        return Status::invalid;
    int device=-1;
    if (hipGetDevice(&device)!=hipSuccess || !uncaptured(static_cast<hipStream_t>(q.st_)))
        return Status::unsupported;
    const auto cells=static_cast<std::size_t>(count)*NativeSawCapture::width;
    out={{&q,q.st_,device},seq,layer,{static_cast<std::uint64_t>(pos),static_cast<std::uint64_t>(count)},
         q.k_,q.v_,NativeSawCapture::width,cells,cells};
    return Status::ok;
}

static Status capture_endpoint(Qwen35& q,SeqKey seq,NativeAcceptedEndpoint& out,
        std::size_t resident) noexcept {
    if (!native_geometry(q,resident) || q.pos()<0) return Status::invalid;
    int device=-1;
    auto stream=static_cast<hipStream_t>(q.st_);
    if (hipGetDevice(&device)!=hipSuccess || !uncaptured(stream)) return Status::unsupported;
    if (hipStreamSynchronize(stream)!=hipSuccess) return Status::poisoned;
    out={{&q,q.st_,device},seq,static_cast<std::uint64_t>(q.pos()),true};
    return Status::ok;
}

static NativeShadowEncodeReceipt encode_capture(const NativeF32Capture& v,const Layout& layout,
    void* arena,std::size_t arena_bytes,float* stage,std::size_t stage_floats,
    sg::Status* flags,std::size_t status_count,std::size_t resident) noexcept {
    const auto n=v.rows.count;
    if (!n || n>NativeSawCapture::limit || v.rows.first>resident ||
        n>resident-v.rows.first || v.token_stride_floats!=NativeSawCapture::width ||
        v.key_floats!=n*NativeSawCapture::width || v.value_floats!=v.key_floats ||
        arena_bytes<layout.arena_bytes() || stage_floats<n*Layout::channels || status_count<n)
        return {Status::invalid,true};
    int device=-1;
    const auto stream=reinterpret_cast<hipStream_t>(const_cast<void*>(v.owner.stream));
    if (hipGetDevice(&device)!=hipSuccess || device!=v.owner.device || !uncaptured(stream))
        return {Status::unsupported,true};
    const std::array<DeviceRange,5> ranges{{
        {v.post_rope_key,v.key_floats*sizeof(float)}, {v.projected_value,v.value_floats*sizeof(float)},
        {arena,layout.arena_bytes()}, {stage,n*Layout::channels*sizeof(float)}, {flags,n*sizeof(*flags)}}};
    if (!range_checks(ranges,device)) return {Status::invalid,true};
    std::array<Layout::Slice,2> kc{},ks{};
    Layout::Slice vc{},vs{};
    for (std::size_t h=0;h<2;++h) {
        if (layout.slice(v.layer,h,Layout::Plane::key_codes,v.rows,kc[h])!=Status::ok ||
            layout.slice(v.layer,h,Layout::Plane::key_scales,v.rows,ks[h])!=Status::ok)
            return {Status::invalid,true};
    }
    if (layout.slice(v.layer,0,Layout::Plane::value_codes,v.rows,vc)!=Status::ok ||
        layout.slice(v.layer,0,Layout::Plane::value_scales,v.rows,vs)!=Status::ok)
        return {Status::invalid,true};
    // Retire each sequence before examining flags or using borrowed views;
    // neither stack buffers nor source pointers are retained asynchronously.
    const auto finish=[&](hipError_t launched) noexcept -> NativeShadowEncodeReceipt {
        if (hipStreamSynchronize(stream)!=hipSuccess) return {Status::poisoned,false};
        if (launched!=hipSuccess) return {Status::invalid,true};
        std::array<sg::Status,NativeSawCapture::limit> host{};
        if (hipMemcpy(host.data(),flags,n*sizeof(*flags),hipMemcpyDeviceToHost)!=hipSuccess)
            return {Status::invalid,true};
        return {std::all_of(host.begin(),host.begin()+n,[](auto x){return x==sg::Status::ok;})
                ? Status::ok : Status::invalid,true};
    };
    auto* a=static_cast<std::byte*>(arena);
    auto result=finish(sg::validate_finite_rows(v.projected_value,n,NativeSawCapture::width,flags,stream));
    if (result.status!=Status::ok) return result;
    for (std::size_t h=0;h<2;++h) {
        constexpr auto pitch=Layout::channels*sizeof(float);
        auto err=hipMemcpy2DAsync(stage,pitch,v.post_rope_key+h*Layout::channels,2*pitch,pitch,n,
                                  hipMemcpyDeviceToDevice,stream);
        if (err==hipSuccess)
            err=sg::encode_fine_key_g64(stage,{reinterpret_cast<std::uint8_t*>(a+kc[h].offset),
                 reinterpret_cast<std::uint16_t*>(a+ks[h].offset),n},flags,stream);
        result=finish(err);
        if (result.status!=Status::ok) return result;
    }
    // This writes only the isolated shadow arena, using native Q8 layout.
    // The base is already offset to the absolute token's head-0 slot.
    try {
        strata::poly::store_q8(v.projected_value,reinterpret_cast<std::int8_t*>(a+vc.offset),
            reinterpret_cast<std::uint16_t*>(a+vs.offset),NativeSawCapture::width,0,
            static_cast<int>(n),stream,NativeSawCapture::width);
        result={hipGetLastError()==hipSuccess ? Status::ok : Status::invalid,true};
    } catch (...) { result={Status::invalid,true}; }
    if (hipStreamSynchronize(stream)!=hipSuccess) return {Status::poisoned,false};
    if (result.status!=Status::ok) return result;
    // A finite FP32 source can still overflow its packed FP16 scale.
    // Validate native Q8 codes/scales before this layer certifies readiness.
    std::array<std::int8_t,NativeSawCapture::limit*NativeSawCapture::width> codes{};
    std::array<std::uint16_t,NativeSawCapture::limit*NativeSawCapture::width/32> scales{};
    const auto code_count=n*NativeSawCapture::width;
    const auto scale_count=code_count/32;
    if (hipMemcpy(codes.data(),a+vc.offset,code_count*sizeof(codes[0]),hipMemcpyDeviceToHost)!=hipSuccess ||
        hipMemcpy(scales.data(),a+vs.offset,scale_count*sizeof(scales[0]),hipMemcpyDeviceToHost)!=hipSuccess)
        return {Status::invalid,true};
    if (std::any_of(codes.begin(),codes.begin()+code_count,[](auto x){return x==-128;}) ||
        std::any_of(scales.begin(),scales.begin()+scale_count,[](auto x){return x>=0x7c00u;}))
        return {Status::invalid,true};
    return result;
}

Status qwen35_capture_view(Qwen35& q,const Qwen35::Block& b,SeqKey seq,int layer,
        std::int64_t pos,int n,NativeF32Capture& out) noexcept {
    return capture_view(q,b,seq,layer,pos,n,out,NativeSawCapture::limit);
}
Status qwen35_capture_endpoint(Qwen35& q,SeqKey seq,NativeAcceptedEndpoint& out) noexcept {
    return capture_endpoint(q,seq,out,NativeSawCapture::limit);
}
NativeShadowEncodeReceipt qwen35_encode_capture(const NativeF32Capture& v,const Layout& layout,
    void* arena,std::size_t bytes,float* stage,std::size_t cells,sg::Status* flags,std::size_t n) noexcept {
    return encode_capture(v,layout,arena,bytes,stage,cells,flags,n,NativeSawCapture::limit);
}
Status qwen35_capture_view_staged512(Qwen35& q,const Qwen35::Block& b,SeqKey seq,int layer,
        std::int64_t pos,int n,NativeF32Capture& out) noexcept {
    return capture_view(q,b,seq,layer,pos,n,out,NativeSawCapture::staged_resident_limit);
}
Status qwen35_capture_endpoint_staged512(Qwen35& q,SeqKey seq,NativeAcceptedEndpoint& out) noexcept {
    if (q.pos()>static_cast<std::int64_t>(NativeSawCapture::staged_resident_limit)) return Status::limit;
    return capture_endpoint(q,seq,out,NativeSawCapture::staged_resident_limit);
}
NativeShadowEncodeReceipt qwen35_encode_capture_staged512(const NativeF32Capture& v,const Layout& layout,
    void* arena,std::size_t bytes,float* stage,std::size_t cells,sg::Status* flags,std::size_t n) noexcept {
    return encode_capture(v,layout,arena,bytes,stage,cells,flags,n,NativeSawCapture::staged_resident_limit);
}
Status qwen35_capture_view_formal640(Qwen35& q,const Qwen35::Block& b,SeqKey seq,int layer,
        std::int64_t pos,int n,NativeF32Capture& out) noexcept {
    return capture_view(q,b,seq,layer,pos,n,out,NativeSawCapture::formal_single_resident_limit);
}
Status qwen35_capture_endpoint_formal640(Qwen35& q,SeqKey seq,NativeAcceptedEndpoint& out) noexcept {
    if (q.pos()>static_cast<std::int64_t>(NativeSawCapture::formal_single_resident_limit)) return Status::limit;
    return capture_endpoint(q,seq,out,NativeSawCapture::formal_single_resident_limit);
}
NativeShadowEncodeReceipt qwen35_encode_capture_formal640(const NativeF32Capture& v,const Layout& layout,
    void* arena,std::size_t bytes,float* stage,std::size_t cells,sg::Status* flags,std::size_t n) noexcept {
    return encode_capture(v,layout,arena,bytes,stage,cells,flags,n,NativeSawCapture::formal_single_resident_limit);
}
} // namespace herd::kv::p1
