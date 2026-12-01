#include "stage3_q400_native_projection.hpp"
#include <cstdlib>
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>

using strata::poly::Dev;
using strata::poly::Engine;
extern "C" void q400_real_lin(Engine*,const Dev&,const float*,float*,int,const void*,int)
    asm("__real__ZN6strata4poly6Engine3linERKNS0_3DevEPKfPfiPKvi");
extern "C" void q400_real_gate(float*,const float*,int,int,int,bool,void*)
    asm("__real__ZN6strata4poly11mul_sigmoidEPfPKfiiibPv");
namespace herd::bfla_v2::stage3::q400_native_projection {
namespace {
using namespace q400_projection;
thread_local Scope* active=nullptr;
void emit_readback(const std::vector<float>& stock,const std::vector<float>& scratch) {
    if (stock.size()!=elements || scratch.size()!=elements)
        throw std::logic_error("incomplete q400 scratch isolation readback");
    const int fd=::open("replacement.scratch.f32le",O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);
    if (fd<0) throw std::runtime_error("cannot exclusively create q400 scratch witness");
    for (const auto* tile:{&stock,&scratch}) {
        auto* p=reinterpret_cast<const char*>(tile->data());
        size_t remaining=elements*sizeof(float);
        while (remaining) {
            const ssize_t n=::write(fd,p,remaining);
            if (n<0 && errno==EINTR) continue;
            if (n<=0) { (void)::close(fd); throw std::runtime_error("short q400 scratch witness"); }
            p+=n; remaining-=static_cast<size_t>(n);
        }
    }
    const int flushed=::fsync(fd);
    const int closed=::close(fd);
    if (flushed || closed) throw std::runtime_error("cannot seal q400 scratch witness");
}
void check(hipError_t s) {
    if (s!=hipSuccess) throw std::runtime_error(hipGetErrorString(s));
}
}
Scope::Scope(strata::poly::Qwen35& q,strata::poly::Qwen35::Block& b,
             bool prompt)
    :q_(q),b_(b),binding_(pregate::native_call(q,b,layer,first,rows,query)),
      output_(q.ao_),stream_(static_cast<hipStream_t>(q.st_)) {
    if (active || !prompt || b.wo.n_in!=static_cast<int>(stride) || !b.wo.p ||
        !output_ || output_==q.att_ || output_==q.qg_ || output_==q.q_)
        throw std::logic_error("unadmitted private q400 WO scope");
    active=this;
}

Scope::~Scope() {
    if (active!=this) std::abort();
    active=nullptr;
    // Also covers enqueue/WO/event failure. Do not release device/host
    // storage unless the stream is retired; no projection fallback.
    if (shadow_ && !retired_proved_ && hipStreamSynchronize(stream_)!=hipSuccess) std::abort();
    if (retired_ && hipEventDestroy(retired_)!=hipSuccess) std::abort();
    if (shadow_ && hipFree(shadow_)!=hipSuccess) std::abort();
}

void Scope::stored() {
    if (state_!=State::fresh) throw std::logic_error("duplicate q400 stored edge");
    state_=State::stored;
}
void Scope::stage_kept(const PreGate& kept) {
    if (state_!=State::stored || staged_) throw std::logic_error("wrong or duplicate q400 kept row staging");
    staged_=true;
    if (handoff_host::finite(kept)) { kept_=kept; use_candidate_=true; }
}
void Scope::stock_gate(const pregate::Gate& g) {
    if (state_!=State::stored || g.output!=q_.att_ || g.gate!=q_.qg_+width ||
        g.width!=static_cast<int>(width) || g.rows!=static_cast<int>(rows*q_heads) || g.stride!=static_cast<int>(2*width) ||
        g.one_gate || g.stream!=stream_)
        throw std::logic_error("wrong q400 stock gate edge");
    state_=State::gating;
    q400_real_gate(g.output,g.gate,g.width,g.rows,g.stride,g.one_gate,stream_);
    check(hipPeekAtLastError());
    state_=State::gated;
}
bool Scope::project(Engine* e,const Dev& w,const float* x,float* y,int n,
                    const void* xq,int rx) {
    if (e!=static_cast<Engine*>(&q_) || &w!=&b_.wo) return false;
    if (state_!=State::gated || x!=q_.att_ || x!=binding_.output ||
        y!=output_ || y!=q_.ao_ || q_.pos()!=first || q_.st_!=stream_ ||
        n!=static_cast<int>(rows) || xq || rx)
        throw std::logic_error("wrong or duplicate q400 WO edge");
    state_=State::projecting;
    const float* chosen=x;
    if (use_candidate_) {
        stock_readback_.resize(elements);
        shadow_readback_.resize(elements);
        check(hipEventCreateWithFlags(&retired_,hipEventDisableTiming));
        check(hipMalloc(&shadow_,elements*sizeof(float)));
        check(hipMemcpyAsync(shadow_,x,elements*sizeof(float),hipMemcpyDeviceToDevice,stream_));
        check(hipMemcpyAsync(shadow_+offset,kept_.data(),stride*sizeof(float),hipMemcpyHostToDevice,stream_));
        // Gate only the detached replacement row. The original all-row
        // gate already queued on stock is never changed or repeated.
        q400_real_gate(shadow_+offset,q_.qg_+2*offset+width,width,q_heads,2*width,false,stream_);
        check(hipPeekAtLastError());
        // On the owner stream these copies observe the actual gated
        // stock and actual gated scratch immediately before the real WO.
        check(hipMemcpyAsync(stock_readback_.data(),x,elements*sizeof(float),hipMemcpyDeviceToHost,stream_));
        check(hipMemcpyAsync(shadow_readback_.data(),shadow_,elements*sizeof(float),hipMemcpyDeviceToHost,stream_));
        chosen=shadow_;
    }
    q400_real_lin(e,w,chosen,y,n,xq,rx);
    if (shadow_) check(hipEventRecord(retired_,stream_));
    state_=State::projected;
    return true;
}
void Scope::finish() {
    if (state_!=State::projected) throw std::logic_error("missing q400 WO edge");
    state_=State::done;
    if (shadow_) {
        check(hipEventSynchronize(retired_));
        retired_proved_=true;
        emit_readback(stock_readback_,shadow_readback_);
    }
}

bool dispatch(Engine* e,const Dev& w,const float* x,float* y,int n,const void* xq,int rx) {
    return active && active->project(e,w,x,y,n,xq,rx);
}
}
extern "C" void q400_wrap_lin(Engine*,const Dev&,const float*,float*,int,const void*,int)
    asm("__wrap__ZN6strata4poly6Engine3linERKNS0_3DevEPKfPfiPKvi");
extern "C" void q400_wrap_lin(Engine* e,const Dev& w,const float* x,float* y,int n,const void* xq,int rx) {
    if (!herd::bfla_v2::stage3::q400_native_projection::dispatch(e,w,x,y,n,xq,rx))
        q400_real_lin(e,w,x,y,n,xq,rx);
}
