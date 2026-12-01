#include "native_saw_prework_attend.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <hip/hip_runtime_api.h>

namespace herd::kv::p1 {
namespace {
thread_local NativeSawPreworkAttend* active=nullptr;
[[noreturn]] void terminal() noexcept {
    std::fputs("SAW pre-work attention terminal; no stock retry or native gate\n",stderr);
    std::_Exit(1);
}
}
NativeSawPreworkScope::NativeSawPreworkScope(NativeSawPreworkAttend& wrapped) noexcept : wrapped_(&wrapped) {
    if (active) terminal();
    active=wrapped_;
}
NativeSawPreworkScope::~NativeSawPreworkScope() {
    if (active!=wrapped_) terminal();
    active=nullptr;
}
} // namespace herd::kv::p1

using Q8=strata::poly::Kvq8;
using Args=decltype(strata::poly::attend);
extern "C" Args saw_prework_real
    asm("__real__ZN6strata4poly6attendEPKfPKtS4_liPfiS5_iiifPviibPKximNS0_4Kvq8ES9_S2_mS5_");
extern "C" Args saw_prework_wrap
    asm("__wrap__ZN6strata4poly6attendEPKfPKtS4_liPfiS5_iiifPviibPKximNS0_4Kvq8ES9_S2_mS5_");
static_assert(std::is_same_v<decltype(saw_prework_wrap),Args>);
extern "C" __attribute__((noinline))
void saw_prework_wrap(const float* q,const std::uint16_t* fk,const std::uint16_t* fv,
        std::int64_t pos,int n,float* score,int chunk,float* out,int dim,int heads,int groups,
        float scale,void* stream,int window,int ring,bool whole,const long long* at,int room,
        std::size_t sf,Q8 k,Q8 v,const float* sinks,std::size_t part,float* ml) {
    using namespace herd::kv::p1;
    using Route=NativeSawPreworkAttend::Route;
    if (active) {
        const auto pc=reinterpret_cast<std::uintptr_t>(
            __builtin_extract_return_addr(__builtin_return_address(0)));
        if (active->same_site(pc)) {
            const auto owner=active->owner();
            int device=-1;
            hipStreamCaptureStatus captured{};
            if (!stream || stream!=owner.stream || hipGetDevice(&device)!=hipSuccess ||
                device!=owner.device ||
                hipStreamIsCapturing(static_cast<hipStream_t>(stream),&captured)!=hipSuccess ||
                captured!=hipStreamCaptureStatusNone)
                terminal();
        }
        const auto chosen=active->route(pc,{q,fk,fv,pos,n,score,chunk,out,dim,heads,groups,scale,stream,
                                    window,ring,whole,at,room,sf,k,v,sinks,part,ml});
        if (chosen==Route::terminal) terminal();
        if (chosen==Route::packed) return;
    }
    saw_prework_real(q,fk,fv,pos,n,score,chunk,out,dim,heads,groups,scale,stream,
                     window,ring,whole,at,room,sf,k,v,sinks,part,ml);
}

bool herd::kv::p1::saw_prework_exact_link_site(const void* original_attn) noexcept {
#if !defined(__linux__) || !defined(__x86_64__)
    return false;
#else
    const auto base=reinterpret_cast<std::uintptr_t>(original_attn);
    if (!base || base>UINTPTR_MAX-NativeSawPreworkAttend::ordinary_return_offset) return false;
    const auto ret=base+NativeSawPreworkAttend::ordinary_return_offset;
    const auto* call=reinterpret_cast<const unsigned char*>(ret-5);
    if (*call!=0xe8) return false;
    std::int32_t rel{};
    std::memcpy(&rel,call+1,sizeof(rel));
    const auto delta=static_cast<std::int64_t>(rel);
    if ((delta<0 && static_cast<std::uint64_t>(-delta)>ret) ||
        (delta>=0 && static_cast<std::uint64_t>(delta)>UINTPTR_MAX-ret)) return false;
    const auto actual=delta<0 ? ret-static_cast<std::uint64_t>(-delta) : ret+static_cast<std::uint64_t>(delta);
    return actual==reinterpret_cast<std::uintptr_t>(&saw_prework_wrap);
#endif
}
