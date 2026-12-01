#include "qwen35_actual_sparse_capture.hpp"
#include <hip/hip_runtime.h>
#include <runtime.hpp>

namespace herd::bfla_v2::stage3::actual_sparse_shadow {
namespace {
static_assert(pregate::min_staged_rows==strata::poly::kStageRows);
static_assert(query>=first && query<first+rows && rows==pregate::max_rows);
void ok(hipError_t e) {
    if (e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
void fence(const void* stream) {
    // Synchronous D2H only after retiring operations on the owning stream.
    // No async copy holds a reference to storage on an error path.
    const auto s=static_cast<hipStream_t>(const_cast<void*>(stream));
    hipStreamCaptureStatus status{};
    ok(hipStreamIsCapturing(s,&status));
    if (status!=hipStreamCaptureStatusNone) throw std::logic_error("unexpected sparse native capture");
    ok(hipStreamSynchronize(s));
}
template<class T> void copy(T* dst,const T* src,std::size_t n) {
    ok(hipMemcpy(dst,src,n*sizeof(T),hipMemcpyDeviceToHost));
}
}
pregate::Call NativeCapture::checked(Q& q,B& b,int il,int pos,int n) {
    if (il!=layer || pos!=static_cast<int>(first) || n!=static_cast<int>(rows))
        throw std::logic_error("wrong absolute q400 native scope");
    return pregate::native_call(q,b,il,pos,n,query); // actual staged shape/stream/runtime guard
}
NativeCapture::NativeCapture(Q& q,B& b,int il,int pos,int n)
    :call_(checked(q,b,il,pos,n)),scope_(call_) {}
NativeCapture::HostKVs::HostKVs(Index end)
    : kc(end*code_stride),vc(end*code_stride),ks(end*scale_stride),vs(end*scale_stride) {}
Backing NativeCapture::HostKVs::view(Index end) const {
    return {{kc.data(),ks.data(),kc.size(),ks.size()},{vc.data(),vs.data(),vc.size(),vs.size()},end};
}
void NativeCapture::HostKVs::read(const Backing& b) {
    copy(kc.data(),b.key.codes,visible*code_stride);
    copy(vc.data(),b.value.codes,visible*code_stride);
    copy(ks.data(),b.key.scales,visible*scale_stride);
    copy(vs.data(),b.value.scales,visible*scale_stride);
}
void NativeCapture::selected_store(Q& q,B& b,int pos,int n,Replay& replay,const std::function<void()>& forward) {
    if (&q!=call_.engine || &b!=call_.block || q.st_!=call_.stream || !q.k_ ||
        pos!=static_cast<int>(first) || n!=static_cast<int>(rows))
        throw std::logic_error("sparse selected store identity mismatch");
    replay.store_with_frame(&b,layer,pos,n,[&]{ original_store(q,b,pos,n,forward); },
        [&](float* dst,std::size_t count){
            if (count!=rows*stage1::Shadow::key_width) throw std::logic_error("wrong Stage1 K tile extent");
            fence(call_.stream);
            copy(dst,q.k_,count); // Stage1 index inputs; never a Stage3 score operand.
        },
        [&](auto&& consume){ capture_after_store(consume); });
    if (state_!=State::captured) throw std::logic_error("sparse capture without selected live replay lease");
}
void NativeCapture::original_store(Q& q,B& b,int pos,int n,const std::function<void()>& native) {
    if (state_!=State::fresh) throw std::logic_error("repeated sparse native store");
    state_=State::failed;
    scope_.store(&q,&b,static_cast<unsigned>(pos),static_cast<unsigned>(n),native);
    state_=State::stored;
}
void NativeCapture::capture_after_store(const std::function<void(const d::Frame&)>& consume) {
    if (state_!=State::stored) throw std::logic_error("sparse store capture without live store");
    state_=State::reading;
    try {
        HostKVs host(first+rows); // tail exists in host memory but never read from device
        Query q{};
        fence(call_.stream);
        copy(q.data(),call_.query+(query-first)*q.size(),q.size());
        host.read(call_.backing);
        consume({call_.engine,call_.block,call_.stream,layer,first,rows,query,
                d::Source::native_q8_bytes_cpu_copy,q,host.view(first+rows)});
        if (state_!=State::reading) throw std::logic_error("reentered sparse store capture");
        state_=State::captured;
    } catch (...) { state_=State::failed; throw; }
}
void NativeCapture::original_gate(const pregate::Gate& gate,Replay& replay,const std::function<void()>& forward) {
    if (state_!=State::captured) throw std::logic_error("sparse gate without selected captured store");
    state_=State::failed;
    scope_.gate(gate,[&](const pregate::Packet& p) {
        if (p.route!=pregate::Route::staged_q8_f16_work || p.layer!=layer ||
            p.begin!=first || p.rows!=rows || p.sample!=query || p.stream!=call_.stream ||
            p.read_only_q8.ready_exclusive!=visible)
            throw std::logic_error("wrong absolute q400 native pre-gate prefix");
        Query q{};
        PreGate dense{};
        HostKVs host(visible);
        fence(p.stream);
        copy(q.data(),p.query,q.size());
        copy(dense.data(),p.native_pre_gate,dense.size());
        host.read(p.read_only_q8);
        replay.before_gate({call_.engine,call_.block,p.stream,layer,first,rows,query,p.route,
                           q,host.view(visible),dense});
    },forward);
    state_=State::gated;
}
void NativeCapture::finish() {
    if (state_!=State::gated) throw std::logic_error("sparse native gate incomplete");
    state_=State::failed;
    scope_.finish();
}
} // namespace herd::bfla_v2::stage3::actual_sparse_shadow
