#include "qwen35_capture_observer.hpp"

#include <strata/poly/kernels.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <stdexcept>

namespace herd::hachiware::sage {
namespace {
using namespace strata::poly;
constexpr Profile profile{40,10,16,2,256,true,true,false,false,false,false};
constexpr unsigned all_layers = (1u << attention_layers) - 1;
constexpr std::size_t max_k = Qwen35CaptureObserver::eval_rows * kv_width;
constexpr std::size_t max_q = Qwen35CaptureObserver::eval_rows * query_width;
#ifdef HERD_HACHI_PRIVATE_Q57_OBSERVATION
constexpr std::size_t pre_gate_cells=2*channels;
#elif defined(HERD_HACHI_PRIVATE_Q56_PRE_GATE)
constexpr std::size_t pre_gate_cells=channels;
#else
constexpr std::size_t pre_gate_cells=0;
#endif
#ifdef HERD_HACHI_PRIVATE_Q56_PRE_GATE
constexpr unsigned pre_gate_query=56, pre_gate_qhead=9;
thread_local Qwen35CaptureObserver* pre_gate_owner=nullptr;
#endif

void hip_ok(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
void status_ok(kv::Status status, const char* message) {
    if (status != kv::Status::ok) throw std::runtime_error(message);
}
}
Qwen35CaptureObserver::Qwen35CaptureObserver(Qwen& q, kv::SeqKey seq, std::uint64_t layout,
        unsigned experts, unsigned anchor, NativeAttention attention, NativeStore store)
    : engine_(q), experts_(experts), anchor_(anchor), native_attend_(attention), native_store_(store),
      stream_(static_cast<hipStream_t>(q.st_)), bridge_(profile, seq, layout,
          cap, cap * floats_per_token * sizeof(float), anchor, true) {
    if (!attention || !store || !stream_ || q.pos() != 0)
        throw std::logic_error("Hachi observer requires fresh engine and original trampolines");
    hip_ok(hipGetDevice(&device_));
    check_runtime();
    if (!event_.open()) throw std::runtime_error("Hachi system-scope event creation failed");
    try {
        hip_ok(hipMalloc(&norms_, max_k * sizeof(float)));
        hip_ok(hipHostMalloc(&host_, (3 * max_k + max_q + pre_gate_cells) * sizeof(float)));
    } catch (...) {
        if (norms_) (void)hipFree(norms_);
        (void)event_.close_drained();
        throw;
    }
}
Qwen35CaptureObserver::~Qwen35CaptureObserver() {
    int current = -1;
    if (hipGetDevice(&current) != hipSuccess || current != device_) return;
    // Failed/ambiguous producer work must not release potentially targeted
    // buffers. The private driver must terminate after invalidation.
    if (dma_in_flight_ && hipStreamSynchronize(stream_) != hipSuccess) return;
    (void)event_.close_drained();
    if (host_) (void)hipHostFree(host_);
    if (norms_) (void)hipFree(norms_);
}
void Qwen35CaptureObserver::check_runtime() {
    int current = -1;
    hip_ok(hipGetDevice(&current));
    const auto& q = engine_;
    const auto& o = q.opt_;
    if (invalid_ || current != device_ || q.st_ != stream_ || q.n_head_ != query_heads ||
        q.n_kv_ != kv_heads || q.head_dim_ != channels || q.n_layer_ != layers ||
        q.n_attn_ != attention_layers || q.n_gdn_ != 30 || q.n_vocab() != 248320 ||
        q.max_context() != cap || q.max_rows() != eval_rows || q.total_experts() != 10240 ||
        experts_ < 1 || experts_ > 10240 || q.cached_experts() != static_cast<int>(experts_) ||
        q.expert_cap_ != static_cast<int>(experts_) || !q.freeze_experts_ || q.sequences() != 1 ||
        q.split_ || q.next_ || q.draft_ || q.recording_ || q.rows_of_ || q.fattn_ || q.fdec_ ||
        !q.images_.empty() || q.kv_ring() || !o.kv_grow || o.kv_resident || o.batch ||
        o.graphs || o.draft || o.window != 1 || o.prompt_batch != eval_rows || o.expert_swaps ||
        o.cpu_share != 0 || o.kv_format != KvFmt::kQ8_0 || !std::isfinite(q.rms_eps_) || q.rms_eps_ <= 0)
        throw std::logic_error("Hachi observer unsupported native runtime profile");
    hipStreamCaptureStatus status{};
    hip_ok(hipStreamIsCapturing(stream_, &status));
    if (status != hipStreamCaptureStatusNone) throw std::logic_error("Hachi observer rejects captured graphs");
}

#if defined(HERD_HACHI_PRIVATE_SINGLETON_DIAG) || defined(HERD_HACHI_PRIVATE_FIRST_LEASE_DIAG)
void Qwen35CaptureObserver::eval(const std::int32_t* tokens, int rows, bool logits) {
    eval_impl(tokens,rows,logits,nullptr,nullptr);
}
#ifdef HERD_HACHI_PRIVATE_SINGLETON_DIAG
void Qwen35CaptureObserver::eval_with_witness(const std::int32_t* tokens, AcceptedWitness witness,
                                               void* context) {
    if (!witness || !context) throw std::invalid_argument("missing private Hachi singleton witness");
    eval_impl(tokens,1,true,witness,context);
}
#else
void Qwen35CaptureObserver::eval_first_lease_with_witness(
        const std::int32_t* tokens, AcceptedWitness witness, void* context) {
#ifdef HERD_HACHI_PRIVATE_Q56_PRE_GATE
    if (anchor_!=39)
        throw std::invalid_argument("private Hachi q56 tap requires anchor layer 39");
#endif
    if (!witness || !context || engine_.pos()!=0 || bridge_.epoch().committed!=0 ||
        bridge_.epoch().revision!=0)
        throw std::invalid_argument("private Hachi first-lease witness requires empty native and capture frontiers");
    eval_impl(tokens,first_lease_rows,false,witness,context);
}
#ifdef HERD_HACHI_PRIVATE_Q56_PRE_GATE
void Qwen35CaptureObserver::eval_q56_with_bank_witness(const std::int32_t* tokens,
        kv::Digest model,kv::Digest rope,AcceptedWitness witness,void* context) {
    const auto nonzero=[](const auto& d) {
        return std::any_of(d.begin(),d.end(),[](auto byte){return byte!=0;});
    };
    if (q56_requested_ || q56_bank_ || !nonzero(model) || !nonzero(rope))
        throw std::invalid_argument("invalid or repeated Hachi q56 bank request");
    q56_requested_.emplace(model,rope);
    try {
        eval_first_lease_with_witness(tokens,witness,context);
    } catch (...) {
        q56_requested_.reset();
        throw;
    }
    q56_requested_.reset();
}
#endif
#ifdef HERD_HACHI_PRIVATE_Q57_OBSERVATION
Qwen35CaptureObserver::Q57Observation Qwen35CaptureObserver::eval_q57_singleton(
        const std::int32_t* token) {
    constexpr auto q=Q57NextRead::query;
    const auto epoch=bridge_.epoch();
    if (!token || invalid_ || active_ || dma_in_flight_ || q57_armed_ || q57_matches_ ||
        q57_submitted_ || q57_same_support_ || !q56_bank_ || !q56_bank_sequence_ ||
        !pre_gate_verified_ || !slot_.idle() || engine_.pos()!=q || engine_.turn(q)!=q ||
        epoch.committed!=q || epoch.revision!=1 || !q56_bank_read())
        throw std::logic_error("Hachi q57 singleton has no exact drained prior bank");
    q57_armed_=true;
#if defined(HERD_HACHI_PRIVATE_Q57_DEVICE_OBSERVATION) || defined(HERD_HACHI_PRIVATE_Q57_FACTOR_DEVICE_OBSERVATION)
#ifndef HERD_HACHI_PRIVATE_Q57_RESIDENT_DEVICE_OBSERVATION
    q57_device_ready_=q57_device_.open();
#endif
#endif
#ifdef HERD_HACHI_PRIVATE_Q57_PROJECTION_OBSERVATION
    q57_projection_open_=q57_projection_.open();
#endif
    std::fill_n(host_+3*max_k+max_q+channels,channels,std::numeric_limits<float>::quiet_NaN());
    try {
        // This does not pass the q56 accepted witness or arm a q56 tap.
        eval(token,1,true);
        const auto reached=bridge_.epoch();
        const auto* data=host_+3*max_k+max_q+channels;
        if (dma_in_flight_ || !slot_.idle() || !q57_same_support_ || q57_matches_!=1 ||
            !q57_submitted_ || reached.layout_generation!=epoch.layout_generation ||
            reached.committed!=q+1 || reached.revision!=2 || !std::all_of(data,data+channels,
                    [](float v){return std::isfinite(v);}))
            throw std::runtime_error("Hachi q57 next-query private observation did not qualify");
        q57_armed_=false;
#ifdef HERD_HACHI_PRIVATE_Q57_FACTOR_DEVICE_OBSERVATION
        if (!q57_device_result_ || !q57_factor_source_)
            throw std::runtime_error("Hachi q57 detached factor-direct device observation did not qualify");
#ifdef HERD_HACHI_PRIVATE_Q57_PROJECTION_OBSERVATION
        if (q57_projection_calls_!=1 || !q57_projection_lent_ || !q57_projection_retired_ ||
            !q57_projection_proof_)
            throw std::runtime_error("Hachi q57 selected projection or independent retirement did not qualify");
        Q57Observation out{{},std::move(*q57_same_support_),std::move(*q57_device_result_),
                              std::move(*q57_factor_source_),{},{}};
        std::copy_n(q57_projection_proof_->audited_stock,q57_projection::cells,out.stock_projection.begin());
        std::copy_n(q57_projection_proof_->audited_candidate,q57_projection::cells,
                    out.selected_projection.begin());
#else
        Q57Observation out{{},std::move(*q57_same_support_),std::move(*q57_device_result_),
                              std::move(*q57_factor_source_)};
#endif
#elif defined(HERD_HACHI_PRIVATE_Q57_DEVICE_OBSERVATION)
        if (!q57_device_result_)
            throw std::runtime_error("Hachi q57 detached device observation did not qualify");
        Q57Observation out{{},std::move(*q57_same_support_),std::move(*q57_device_result_)};
#else
        Q57Observation out{{},std::move(*q57_same_support_)};
#endif
        std::copy_n(data,channels,out.stock_pre_gate.begin());
        return out;
    } catch (...) { q57_armed_=false; invalidate(); throw; }
}
#endif
#endif
void Qwen35CaptureObserver::eval_impl(const std::int32_t* tokens, int rows, bool logits,
                                     AcceptedWitness witness, void* context) {
#else
void Qwen35CaptureObserver::eval(const std::int32_t* tokens, int rows, bool logits) {
#endif
    bool reserved = false, committed = false;
    try {
        check_runtime();
        const auto pos = engine_.pos();
        if (active_ || current_layer_ != -1 || !tokens || pos < 0 || pos > cap ||
            static_cast<std::uint64_t>(pos) != bridge_.epoch().committed ||
            rows < 1 || rows > eval_rows || rows > cap - pos)
            throw std::logic_error("Hachi observer invalid eval range or scope");
        status_ok(bridge_.reserve(bridge_.epoch(), static_cast<unsigned>(rows), lease_),
                  "Hachi observer lease reserve failed");
        reserved = true;
        PublicationTicket t{};
        status_ok(bridge_.reserve_publication(lease_, static_cast<unsigned>(rows), t),
                  "Hachi observer ticket reserve failed");
        active_ = true;
        seen_ = 0;
        dma_in_flight_ = true;
#ifdef HERD_HACHI_PRIVATE_Q56_PRE_GATE
        pre_gate_armed_=pos==0 && witness && rows==first_lease_rows && !logits && anchor_==39;
#endif
        engine_.eval(tokens, rows, logits);
        active_ = false;
        check_runtime();
        if (seen_ != all_layers || engine_.pos() != pos + rows)
            throw std::logic_error("Hachi observer incomplete native capture");
        // The new recording is issued after the last native/capture work.
        // The observer is deliberately synchronous and serial; one fence,
        // no polling, before proving event completion to the ticket.
        status_ok(slot_.record(bridge_, t, static_cast<unsigned>(device_),
                              reinterpret_cast<std::uintptr_t>(stream_)),
                  "Hachi observer event recording/binding failed");
        hip_ok(hipStreamSynchronize(stream_));
        dma_in_flight_ = false;
#ifdef HERD_HACHI_PRIVATE_Q56_PRE_GATE
        if (pre_gate_armed_) {
            pre_gate_armed_=false;
            const auto* out=host_+3*max_k+max_q;
            if (pre_gate_matches_!=1 || !pre_gate_submitted_ ||
                !std::all_of(out,out+channels,[](float v){return std::isfinite(v);}))
                throw std::logic_error("Hachi q56 pre-gate copy did not qualify");
            pre_gate_verified_=true;
        }
#endif
        status_ok(slot_.observe(bridge_, t), "Hachi observer recorded event did not complete");
        status_ok(bridge_.commit(lease_, static_cast<unsigned>(rows),
                                static_cast<std::uint64_t>(engine_.pos())),
                  "Hachi observer native frontier commit failed");
        committed = true;
#if defined(HERD_HACHI_PRIVATE_SINGLETON_DIAG) || defined(HERD_HACHI_PRIVATE_FIRST_LEASE_DIAG)
        // Hold a thrown diagnostic until normal event detach and retirement;
        // it must not leak an otherwise fully drained publication slot.
        std::exception_ptr witness_failure;
        if (witness) {
            try {
#ifdef HERD_HACHI_PRIVATE_SINGLETON_DIAG
                if (!bridge_.publication_ready(t) || rows!=1)
                    throw std::runtime_error("private Hachi singleton lacks live accepted ticket");
#else
                if (!bridge_.publication_ready(t) || pos!=0 || rows!=first_lease_rows || logits ||
                    t.base.committed!=0 || t.base.revision!=0 ||
                    t.frontier.committed!=first_lease_rows || t.frontier.revision!=1)
                    throw std::runtime_error("private Hachi first lease lacks exact live accepted ticket");
#endif
                witness(bridge_,t,context);
            } catch (...) { witness_failure=std::current_exception(); }
        }
#endif
        // Normal observation keeps its old callback and ticket semantics.
        // A dedicated q56 branch owns the only mutable access.
#ifdef HERD_HACHI_PRIVATE_Q56_PRE_GATE
        std::optional<FactorizedHeadBank> q56_next;
        if (pre_gate_verified_ && q56_requested_ && !witness_failure) {
            try {
                if (!bridge_.publication_ready(t) || bridge_.acquire_bank() || t.lease_id!=1 || t.serial!=1 ||
                    t.base.committed!=0 || t.base.revision!=0 || t.frontier.committed!=first_lease_rows ||
                    t.frontier.revision!=1 || engine_.pos()!=first_lease_rows)
                    throw std::logic_error("Hachi q56 bank lacks exact new completed ticket");
                std::vector<TokenId> ids;
                for (TokenId id=49;id<=pre_gate_query;++id) {
                    if (engine_.turn(id)!=id)
                        throw std::logic_error("Hachi q56 bank requires ordinary text turns");
                    ids.push_back(id);
                }
                RetainedPositions selected;
                for (auto& head: selected) head=ids;
                const auto& [model,rope]=*q56_requested_;
                const FactorSource source{t.sequence,t.frontier,{39,1},channels,
                    FactorDomain::normalized_pre_rope_key,FactorDomain::original_value,
                    {model,rope,engine_.n_rot_,engine_.theta_scale_,true,false,false,false,false},ids};
                q56_next=FactorizedHeadBank::publish(bridge_,t,{},selected,source,1,1);
                if (!q56_next)
                    throw std::runtime_error("Hachi q56 D256 rank-1 private factor bank did not qualify");
            } catch (...) { witness_failure=std::current_exception(); }
        }
        const auto detached=slot_.revoke(bridge_,t);
        if (detached!=(q56_next ? kv::Status::stale : kv::Status::ok))
            throw std::runtime_error("Hachi q56 event detach disagrees with exact ticket consumption");
#else
        status_ok(slot_.revoke(bridge_, t), "Hachi observer ticket detach failed");
#endif
        status_ok(slot_.retire(t, true), "Hachi observer event retirement failed");
#ifdef HERD_HACHI_PRIVATE_Q56_PRE_GATE
        if (q56_next) {
#ifdef HERD_HACHI_PRIVATE_Q57_RESIDENT_DEVICE_OBSERVATION
            // The original producer slot retired immediately above. The
            // private factor-payload write uses a separate resident event.
            q57_device_ready_=q57_device_.publish_accepted(bridge_,*q56_next,t,true,device_,stream_);
#endif
            q56_bank_sequence_=t.sequence;
            q56_bank_=std::move(q56_next);
        }
#endif
#if defined(HERD_HACHI_PRIVATE_SINGLETON_DIAG) || defined(HERD_HACHI_PRIVATE_FIRST_LEASE_DIAG)
        if (witness_failure) std::rethrow_exception(witness_failure);
#endif
        std::fprintf(stderr,"HACHI_CAPTURE pos=%lld rows=%d layer_mask=%03x anchor=%u n_rot=%d theta=%.9g eps=%.9g sections=%d event=completed\n",
                     static_cast<long long>(pos),rows,seen_,anchor_,engine_.n_rot_,
                     engine_.theta_scale_,engine_.rms_eps_,engine_.sections_);
    } catch (...) {
        active_ = false;
#ifdef HERD_HACHI_PRIVATE_Q56_PRE_GATE
        pre_gate_armed_=false;
#endif
        invalidate();
        if (reserved && !committed) (void)bridge_.discard(lease_, true);
        throw;
    }
}

void Qwen35CaptureObserver::attend(Qwen* q, Block& b, int layer, std::int64_t pos, int rows) {
    if (!active_ || invalid_ || current_layer_ != -1 || q != &engine_ || layer < 3 ||
        layer >= static_cast<int>(layers) || layer % 4 != 3 ||
        &b != &q->blocks_.at(static_cast<std::size_t>(layer)) || b.gdn ||
        pos < 0 || static_cast<std::uint64_t>(pos) != lease_.reserved.first ||
        rows < 1 || static_cast<std::uint64_t>(rows) != lease_.reserved.count ||
        seen_ != ((1u << (layer / 4)) - 1u))
        throw std::logic_error("Hachi observer unexpected attention dispatch");
    current_layer_ = layer;
    store_seen_ = false;
#ifdef HERD_HACHI_PRIVATE_Q56_PRE_GATE
    const bool q56_tap=pre_gate_armed_ && anchor_==39 && layer==39 && pos==0 && rows==first_lease_rows &&
                   bridge_.epoch().committed==0 && bridge_.epoch().revision==0;
    bool tap=q56_tap;
#ifdef HERD_HACHI_PRIVATE_Q57_OBSERVATION
    tap=tap || (q57_armed_ && anchor_==39 && layer==39 && pos==Q57NextRead::query &&
                rows==1 && lease_.id==2 && bridge_.epoch().committed==Q57NextRead::query &&
                bridge_.epoch().revision==1);
#endif
    if (tap && pre_gate_owner)
        throw std::logic_error("Hachi q56 pre-gate owner already active");
    if (tap) {
        if (q56_tap)
            std::fill_n(host_+3*max_k+max_q,channels,std::numeric_limits<float>::quiet_NaN());
        pre_gate_owner=this;
    }
#endif
    try {
        native_attend_(q,b,layer,pos,rows);
#ifdef HERD_HACHI_PRIVATE_Q56_PRE_GATE
        if (tap) pre_gate_owner=nullptr;
#endif
        if (!store_seen_) throw std::logic_error("Hachi observer missing original store");
        seen_ |= 1u << (layer / 4);
        current_layer_ = -1;
    } catch (...) {
#ifdef HERD_HACHI_PRIVATE_Q56_PRE_GATE
        if (tap) pre_gate_owner=nullptr;
#endif
        current_layer_ = -1;
        throw;
    }
}

void Qwen35CaptureObserver::store(Qwen* q, Block& b, std::int64_t pos, int rows) {
    if (!active_ || invalid_ || q != &engine_ || current_layer_ < 0 || store_seen_ ||
        &b != &q->blocks_.at(static_cast<std::size_t>(current_layer_)) ||
        pos < 0 || static_cast<std::uint64_t>(pos) != lease_.reserved.first ||
        rows < 1 || static_cast<std::uint64_t>(rows) != lease_.reserved.count ||
        !q->kraw_ || !q->k_ || !q->v_ || !q->q_ || !b.k_norm.p)
        throw std::logic_error("Hachi observer invalid or duplicate native store");
    store_seen_ = true;
    native_store_(q,b,pos,rows);
    // Reuse the pinned native RMS and weight kernel with an empty rotation;
    // never invert RoPE, and never mutate native scratch or native caches.
    head_norm_rope(q->kraw_, channels, static_cast<const float*>(b.k_norm.p), norms_, channels, kv_heads,
                   0, 1.f, pos, rows, q->rms_eps_, stream_, nullptr, nullptr, 0, nullptr);
    hip_ok(hipPeekAtLastError());
    const auto k = static_cast<std::size_t>(rows) * kv_width;
    const auto nq = static_cast<std::size_t>(rows) * query_width;
    const bool anchor = static_cast<unsigned>(current_layer_) == anchor_;
    auto copy = [&](float* dst, const float* src, std::size_t count) {
        hip_ok(hipMemcpyAsync(dst, src, count * sizeof(float), hipMemcpyDeviceToHost, stream_));
    };
    copy(host_, norms_, k);
    copy(host_ + max_k, q->v_, k);
    copy(host_ + 2*max_k, q->k_, k);
    if (anchor) copy(host_ + 3*max_k, q->q_, nq);
    // Scratch is bounded to one layer; wait until these exact copies finish
    // before passing their host views or reusing the capture staging.
    hip_ok(hipStreamSynchronize(stream_));
    status_ok(bridge_.capture(lease_, LayerCapture{static_cast<unsigned>(current_layer_),
        static_cast<std::uint64_t>(pos), static_cast<std::uint64_t>(rows), {host_, k},
        {host_ + max_k, k}, {host_ + 2*max_k, k},
        anchor ? HostRows{host_ + 3*max_k, nq} : HostRows{nullptr,0}, true}),
        "Hachi observer invalid layer capture");
#ifdef HERD_HACHI_PRIVATE_Q57_OBSERVATION
    if (q57_armed_ && current_layer_==39 && pos==Q57NextRead::query && rows==1 &&
        lease_.id==2 && q56_bank_ && pre_gate_owner==this) {
        // Stock attention remains authoritative even on private comparison
        // refusal: no error is thrown through this original store route.
        try {
            if (auto read=Q57NextRead::prepare(bridge_,*q56_bank_,lease_)) {
                q57_same_support_=compare_q57_same_support(bridge_,*q56_bank_,*read);
#if defined(HERD_HACHI_PRIVATE_Q57_DEVICE_OBSERVATION) || defined(HERD_HACHI_PRIVATE_Q57_FACTOR_DEVICE_OBSERVATION)
                if (q57_same_support_ && q57_device_ready_ && read->still_current(bridge_,*q56_bank_)) {
#ifdef HERD_HACHI_PRIVATE_Q57_FACTOR_DEVICE_OBSERVATION
                    auto source=read->pack_retained(bridge_,*q56_bank_);
                    // q57's pending self and exact immutable prior factor
                    // loan remain live until this provider's actual event.
#ifdef HERD_HACHI_PRIVATE_Q57_RESIDENT_DEVICE_OBSERVATION
                    // Full packet is retained for offline proof only.
                    // Actual provider submits Q/self, not a second factor upload.
                    auto got=source ? q57_device_.run_q57(bridge_,*q56_bank_,*read,stream_) : std::nullopt;
#else
                    auto got=source ? q57_device_.run(*source,stream_,device_) : std::nullopt;
#endif
#else
                    q57_device::Source source{};
                    std::copy_n(read->post_rope_query().begin(),channels,source.query);
                    std::copy_n(read->self_k().begin(),channels,source.self_key);
                    std::copy_n(read->self_v().begin(),channels,source.self_value);
                    const auto& kept=read->committed_rows();
                    for (std::size_t i=0;i<q57_device::retained;++i) {
                        std::copy_n(kept.keys.begin()+i*channels,channels,source.key[i]);
                        std::copy_n(kept.values.begin()+i*channels,channels,source.value[i]);
                    }
                    // The owning read and exact pending lease remain live
                    // until the provider's own one-shot event retires.
                    auto got=q57_device_.run(source,stream_,device_);
#endif
                    if (got && read->still_current(bridge_,*q56_bank_)) {
                        bool matches=true;
                        for (std::size_t c=0;c<channels;++c) {
                            const double ref=static_cast<double>(q57_same_support_->factorized_retained_with_self[c]);
                            // Fixed FP64 arithmetic parity diagnostic, not a model quality gate.
                            matches &= std::isfinite(ref) &&
                                std::fabs(static_cast<long double>((*got)[c])-ref)<=
                                5e-12L*(1+std::fabs(static_cast<long double>(ref)));
                        }
                        if (matches) {
                            q57_device_result_=std::move(got);
#ifdef HERD_HACHI_PRIVATE_Q57_FACTOR_DEVICE_OBSERVATION
                            q57_factor_source_=std::move(source);
#endif
                        }
                    }
                }
#endif
            }
        } catch (...) { q57_same_support_.reset(); }
    }
#endif
}

#ifdef HERD_HACHI_PRIVATE_Q56_PRE_GATE
void Qwen35CaptureObserver::tap_q56_pre_gate(float* acc,const float* gate,int n,int rows,
        int stride,bool one_gate,void* stream) noexcept {
    if (pre_gate_owner!=this || !active_ || invalid_ || !store_seen_ || current_layer_!=39 ||
        anchor_!=39 ||
        !host_ || !acc || !engine_.qg_ || acc!=engine_.att_ || gate!=engine_.qg_+channels ||
        n!=channels || stride!=2*channels || one_gate || stream!=stream_) return;
    std::size_t scratch_row=pre_gate_query, host_plane=0;
    auto* submitted=&pre_gate_submitted_;
#ifdef HERD_HACHI_PRIVATE_Q57_OBSERVATION
    if (q57_armed_) {
        if (!q57_same_support_ || lease_.reserved.first!=Q57NextRead::query ||
            lease_.reserved.count!=1 || lease_.id!=2 || rows!=query_heads ||
            engine_.pos()!=Q57NextRead::query || ++q57_matches_!=1) return;
        scratch_row=0;
        host_plane=1;
        submitted=&q57_submitted_;
    } else
#endif
    if (!pre_gate_armed_ || lease_.reserved.first!=0 || lease_.reserved.count!=first_lease_rows ||
        rows!=first_lease_rows*query_heads || engine_.pos()!=0 || ++pre_gate_matches_!=1) return;
    int device=-1;
    if (hipGetDevice(&device)!=hipSuccess || device!=device_) return;
    const auto offset=(scratch_row*query_heads+pre_gate_qhead)*channels*sizeof(float);
    const auto acc_addr=reinterpret_cast<std::uintptr_t>(acc);
    if (offset>std::numeric_limits<std::uintptr_t>::max()-acc_addr) return;
    const auto addr=acc_addr+offset;
    const auto* src=reinterpret_cast<const float*>(addr);
    hipPointerAttribute_t attributes{};
    void* base=nullptr;
    std::size_t bytes=0;
    if (hipPointerGetAttributes(&attributes,src)!=hipSuccess || attributes.type!=hipMemoryTypeDevice ||
        attributes.isManaged || attributes.device!=device ||
        hipMemGetAddressRange(&base,&bytes,const_cast<float*>(src))!=hipSuccess || !base) return;
    const auto b=reinterpret_cast<std::uintptr_t>(base);
    if (addr<b || addr-b>bytes || channels*sizeof(float)>bytes-(addr-b)) return;
    *submitted=hipMemcpyAsync(host_+3*max_k+max_q+host_plane*channels,src,channels*sizeof(float),
                              hipMemcpyDeviceToHost,stream_)==hipSuccess;
}

const float* Qwen35CaptureObserver::q56_pre_gate() const noexcept {
    const auto epoch=bridge_.epoch();
    return pre_gate_verified_ && !invalid_ && !active_ && epoch.committed==first_lease_rows &&
           epoch.revision==1 ? host_+3*max_k+max_q : nullptr;
}

std::optional<FactorizedHeadBank::ReadLease> Qwen35CaptureObserver::q56_bank_read() const {
    if (!pre_gate_verified_ || invalid_ || active_ || !q56_bank_ || !q56_bank_sequence_)
        return std::nullopt;
    return q56_bank_->acquire(bridge_,*q56_bank_sequence_,pre_gate_query);
}

extern "C" void hachi_real_gate(float*,const float*,int,int,int,bool,void*)
    asm("__real__ZN6strata4poly11mul_sigmoidEPfPKfiiibPv");
#ifdef HERD_HACHI_PRIVATE_Q57_PROJECTION_OBSERVATION
void Qwen35CaptureObserver::after_q57_stock_gate(float* acc,const float* gate,int n,int rows,
        int stride,bool one_gate,void* stream) noexcept {
    if (pre_gate_owner!=this || !q57_armed_ || !active_ || invalid_ || !store_seen_ ||
        current_layer_!=39 || lease_.id!=2 || lease_.reserved.first!=Q57NextRead::query ||
        lease_.reserved.count!=1 || engine_.pos()!=Q57NextRead::query ||
        !(lease_.base==bridge_.epoch()) || q57_matches_!=1 || q57_choice_ ||
        !acc || !engine_.qg_ || acc!=engine_.att_ || gate!=engine_.qg_+channels ||
        n!=channels || rows!=query_heads || stride!=2*channels || one_gate || stream!=stream_)
        return;
    const q57_projection::Call exact{static_cast<strata::poly::Engine*>(&engine_),
        &engine_.blocks_[39].wo,acc,engine_.ao_,1,nullptr,0,stream};
    q57_choice_.emplace(exact);
    if (q57_projection_open_ && q57_device_result_) {
        auto proof=q57_projection_.after_stock_gate(exact,gate,*q57_device_result_,hachi_real_gate,device_);
        if (proof && q57_choice_->prepare(proof->detached,proof->audited_stock,proof->audited_candidate,true))
            q57_projection_proof_=std::move(proof);
    }
}

const float* Qwen35CaptureObserver::select_q57_projection(const q57_projection::Call& call) noexcept {
    if (pre_gate_owner!=this || !q57_armed_ || !q57_choice_) return call.input;
    const auto chosen=q57_choice_->select(call);
    using D=q57_projection::Decision;
    if (chosen.decision==D::passthrough) return call.input;
    if (!active_ || invalid_ || current_layer_!=39 || engine_.pos()!=Q57NextRead::query ||
        !(lease_.base==bridge_.epoch()) || lease_.id!=2 || q57_matches_!=1 ||
        chosen.decision==D::duplicate ||
        (chosen.decision==D::exact_stock && !q57_projection_.can_preselect_stock())) {
        std::fputs("Hachi q57 duplicate/ambiguous private projection selection\n",stderr);
        std::_Exit(1);
    }
    ++q57_projection_calls_;
    if (chosen.decision==D::exact_candidate) {
        if (!q57_projection_.lend(chosen.input)) {
            std::fputs("Hachi q57 could not lend selected input; no late fallback\n",stderr);
            std::_Exit(1);
        }
        q57_projection_lent_=true;
    }
    return chosen.input;
}

void Qwen35CaptureObserver::retire_q57_projection(const float* chosen) noexcept {
    if (!q57_projection_proof_ || chosen!=q57_projection_proof_->detached) return;
    if (!q57_projection_lent_ || !q57_projection_.retire_after_projection(stream_)) {
        std::fputs("Hachi q57 selected input retirement unknown; no late fallback\n",stderr);
        std::_Exit(1);
    }
    q57_projection_retired_=true;
}

extern "C" void hachi_real_lin(strata::poly::Engine*,const strata::poly::Dev&,const float*,float*,
                int,const void*,int) asm("__real__ZN6strata4poly6Engine3linERKNS0_3DevEPKfPfiPKvi");
extern "C" void hachi_wrap_lin(strata::poly::Engine*,const strata::poly::Dev&,const float*,float*,
                int,const void*,int) asm("__wrap__ZN6strata4poly6Engine3linERKNS0_3DevEPKfPfiPKvi");
extern "C" void hachi_wrap_lin(strata::poly::Engine* receiver,const strata::poly::Dev& weight,
        const float* x,float* y,int n,const void* xq,int rows_per_x) {
    auto* owner=pre_gate_owner;
    const float* chosen=x;
    if (owner && receiver)
        chosen=owner->select_q57_projection({receiver,&weight,x,y,n,xq,rows_per_x,receiver->st_});
    hachi_real_lin(receiver,weight,chosen,y,n,xq,rows_per_x);
    if (owner && chosen!=x) owner->retire_q57_projection(chosen);
}
#endif
extern "C" void hachi_wrap_gate(float*,const float*,int,int,int,bool,void*)
    asm("__wrap__ZN6strata4poly11mul_sigmoidEPfPKfiiibPv");
extern "C" void hachi_wrap_gate(float* acc,const float* gate,int n,int rows,int stride,bool one_gate,void* stream) {
    if (auto* owner=pre_gate_owner)
        owner->tap_q56_pre_gate(acc,gate,n,rows,stride,one_gate,stream);
    hachi_real_gate(acc,gate,n,rows,stride,one_gate,stream);
#ifdef HERD_HACHI_PRIVATE_Q57_PROJECTION_OBSERVATION
    if (auto* owner=pre_gate_owner)
        owner->after_q57_stock_gate(acc,gate,n,rows,stride,one_gate,stream);
#endif
}
#endif
} // namespace herd::hachiware::sage
