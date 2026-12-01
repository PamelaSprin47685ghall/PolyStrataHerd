#include "p19_stock_candidate.hpp"
#include "strata/poly/kernels.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace herd::leapquant::sage::probe {
namespace {
using S=Qwen35P19Observation;
namespace h=p19_restore_handoff;
constexpr auto P=S::lengths[S::start_past], M=S::lengths[S::start_matrix];
constexpr auto Pair=P+M, Row=S::lengths[S::gated], Inputs=S::offset(S::end_past);
constexpr std::size_t qkv=10,gated=11,slots=12;
constexpr std::size_t extent(std::size_t i) {
    return i<10 ? S::lengths[i] : i==qkv ? S::lengths[S::proj] : Row;
}
constexpr auto bytes(std::size_t n) {return n*sizeof(float);}
auto id(const void* p) {return reinterpret_cast<std::uintptr_t>(p);}
void req(bool good,const char* reason) {if (!good) throw std::logic_error(reason);}
void hip(hipError_t status) {if (status!=hipSuccess) throw std::runtime_error(hipGetErrorString(status));}
bool same(const float* a,const float* b,std::size_t n) {return std::memcmp(a,b,bytes(n))==0;}
constexpr float eps=std::bit_cast<float>(std::uint32_t{0x358637bd});

struct Work {
    hipStream_t stream;
    hipEvent_t imported{},terminal{};
    std::array<float*,slots> device{};
    float* pinned=nullptr;
    bool pending=false;
    explicit Work(hipStream_t s):stream(s) {}
    ~Work() {
        if (pending && hipStreamSynchronize(stream)!=hipSuccess) {
            std::fputs("p19 candidate: unknown retirement; refusing buffer destruction\n",stderr);
            std::_Exit(3);
        }
        for (auto p:device) if (p) (void)hipFree(p);
        if (pinned) (void)hipHostFree(pinned);
        if (imported) (void)hipEventDestroy(imported);
        if (terminal && terminal!=imported) (void)hipEventDestroy(terminal);
    }
    h::Region region(std::size_t i) const noexcept {return {id(device[i]),bytes(extent(i))};}
    void allocate() {
        for (std::size_t i=0;i<device.size();++i) {
            hip(hipMalloc(&device[i],bytes(extent(i))));
            const auto r=region(i);
            req(h::room(r,bytes(extent(i))),"invalid p19 candidate GPU extent");
            for (std::size_t j=0;j<i;++j)
                req(!h::overlap(r,region(j)),"aliased p19 candidate GPU allocation");
        }
        hip(hipHostMalloc(&pinned,bytes(Inputs+2*Pair+Row)));
        hip(hipEventCreateWithFlags(&imported,hipEventDisableTiming));
        hip(hipEventCreateWithFlags(&terminal,hipEventDisableTiming));
        req(imported && terminal && imported!=terminal,"p19 candidate events alias");
    }
    void upload(std::size_t i,const float* src) {
        pending=true;
        hip(hipMemcpyAsync(device[i],src,bytes(extent(i)),hipMemcpyHostToDevice,stream));
    }
    void read(float* dest,std::size_t i) {
        pending=true;
        hip(hipMemcpyAsync(dest,device[i],bytes(extent(i)),hipMemcpyDeviceToHost,stream));
    }
    void retire(hipEvent_t event) {
        hip(hipEventRecord(event,stream));
        hip(hipEventSynchronize(event));
        hip(hipStreamSynchronize(stream));
        pending=false;
    }
};
}

P19StockCandidate::Receipt P19StockCandidate::submit_once(Source& owner,Source::Loan native,
                                                          std::uint64_t generation) {
    req(native && native==owner.evidence_.lock() && !owner.candidate_started_ &&
        !owner.active_ && !owner.pending_ && owner.q_.pos()==20 &&
        native->owner==id(&owner.q_) && native->stream==id(owner.stream_) &&
        native->token==owner.token_ && native->generation==owner.generation_ &&
        generation>native->generation && native->packed.size()==S::offset(S::count) &&
        native->original_conv_==owner.native_conv_,
        "wrong or consumed native p19 source loan");
    owner.profile();
    owner.canonical_pair();
    owner.candidate_started_=true;
    Work w(static_cast<hipStream_t>(owner.stream_));
    w.allocate();
    req(id(w.imported)!=native->source_recording && id(w.imported)!=native->terminal_recording &&
        id(w.terminal)!=native->source_recording && id(w.terminal)!=native->terminal_recording,
        "candidate event aliases a live native observation");
    std::copy_n(native->packed.data(),Inputs,w.pinned);
    auto* imported=w.pinned+Inputs;
    auto* terminal=imported+Pair;
    std::fill_n(imported,2*Pair+Row,std::numeric_limits<float>::quiet_NaN());
    auto& d=w.device;
    for (std::size_t i=0;i<10;++i)
        w.upload(i,w.pinned+S::offset(static_cast<S::Plane>(i)));
    w.read(imported,S::start_past);
    w.read(imported+P,S::start_matrix);
    w.retire(w.imported);
    req(same(imported,native->packed.data(),Pair),"candidate p19 import is not exact");

    // The original trampoline bypasses the observation hook, which is no
    // longer active. Neither call sees the engine's writable GPU buffers.
    w.pending=true;
    native->original_conv_(d[S::proj],d[S::start_past],d[S::conv_weight],d[qkv],8192,1,
                           w.stream,nullptr,0,0);
    hip(hipGetLastError());
    strata::poly::gdn_step(d[qkv],d[S::alpha],d[S::beta],d[S::dt],d[S::a],d[S::start_matrix],
                          d[S::z],d[S::norm],d[gated],128,32,16,1,eps,w.stream,nullptr,0,0);
    hip(hipGetLastError());
    w.read(terminal,S::start_past);
    w.read(terminal+P,S::start_matrix);
    w.read(terminal+Pair,gated);
    w.retire(w.terminal);
    owner.profile();
    owner.canonical_pair();
    req(owner.q_.pos()==20 && same(terminal,native->packed.data()+Inputs,Pair+Row),
        "candidate p20 pair or first row differs from native observation");
    return Receipt(new const Evidence(std::move(native),generation,id(w.imported),id(w.terminal),
                   w.region(S::start_past),w.region(S::start_matrix),
                   imported,imported+Pair,terminal,terminal+Pair+Row));
}

} // namespace herd::leapquant::sage::probe
