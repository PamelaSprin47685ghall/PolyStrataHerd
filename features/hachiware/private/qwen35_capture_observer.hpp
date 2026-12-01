#pragma once

// Isolated pinned Sage/HIP unit; no static hook registration or install.
#include "hachiware/hip_publication_event.hpp"
#include "hachiware/sage_capture_bridge.hpp"
#include <qwen35.hpp>

#if defined(HERD_HACHI_PRIVATE_SINGLETON_DIAG) && defined(HERD_HACHI_PRIVATE_FIRST_LEASE_DIAG)
#error Private Hachi witnesses require separate images
#endif
#if defined(HERD_HACHI_PRIVATE_Q56_PRE_GATE) && !defined(HERD_HACHI_PRIVATE_FIRST_LEASE_DIAG)
#error q56 pre-gate tap requires the private first-lease image
#endif
#ifdef HERD_HACHI_PRIVATE_Q56_PRE_GATE
#include "factorized_head_bank.hpp"
#endif
#ifdef HERD_HACHI_PRIVATE_Q57_OBSERVATION
#ifndef HERD_HACHI_PRIVATE_Q56_PRE_GATE
#error q57 observation requires the opt-in q56 bank image
#endif
#include "q57_same_support.hpp"
#endif
#ifdef HERD_HACHI_PRIVATE_Q57_DEVICE_OBSERVATION
#ifndef HERD_HACHI_PRIVATE_Q57_OBSERVATION
#error q57 device observation requires the private singleton observation image
#endif
#include "q57_detached_provider.hpp"
#endif
#ifdef HERD_HACHI_PRIVATE_Q57_FACTOR_DEVICE_OBSERVATION
#if !defined(HERD_HACHI_PRIVATE_Q57_OBSERVATION) || defined(HERD_HACHI_PRIVATE_Q57_DEVICE_OBSERVATION)
#error q57 factor device image requires the private singleton and excludes the dense device provider
#endif
#include "q57_factor_device_provider.hpp"
#endif
#ifdef HERD_HACHI_PRIVATE_Q57_PROJECTION_OBSERVATION
#ifndef HERD_HACHI_PRIVATE_Q57_FACTOR_DEVICE_OBSERVATION
#error q57 projection image requires the compact factor-device observation
#endif
#include "q57_projection_stage.hpp"
#endif
#ifdef HERD_HACHI_PRIVATE_Q57_RESIDENT_DEVICE_OBSERVATION
#if !defined(HERD_HACHI_PRIVATE_Q57_FACTOR_DEVICE_OBSERVATION)
#error q57 resident observation needs the compact private mode
#endif
#include "q57_resident_adapter.hpp"
#endif

namespace herd::hachiware::sage {
class Qwen35CaptureObserver final {
public:
    using Qwen = strata::poly::Qwen35;
    using Block = Qwen::Block;
    using NativeAttention = void (*)(Qwen*, Block&, int, std::int64_t, int);
    using NativeStore = void (*)(Qwen*, Block&, std::int64_t, int);

    static constexpr int cap = 128, eval_rows = 128;
    Qwen35CaptureObserver(Qwen&, kv::SeqKey, std::uint64_t layout, unsigned expected_experts,
                          unsigned anchor, NativeAttention, NativeStore);
    ~Qwen35CaptureObserver();
    Qwen35CaptureObserver(const Qwen35CaptureObserver&) = delete;
    Qwen35CaptureObserver& operator=(const Qwen35CaptureObserver&) = delete;
    void eval(const std::int32_t* tokens, int rows, bool logits);
#if defined(HERD_HACHI_PRIVATE_SINGLETON_DIAG) || defined(HERD_HACHI_PRIVATE_FIRST_LEASE_DIAG)
    using AcceptedWitness = void (*)(const CaptureBridge&, const PublicationTicket&, void*);
#endif
#ifdef HERD_HACHI_PRIVATE_SINGLETON_DIAG
    void eval_with_witness(const std::int32_t* tokens, AcceptedWitness witness, void* context);
#endif
#ifdef HERD_HACHI_PRIVATE_FIRST_LEASE_DIAG
    static constexpr int first_lease_rows=57;
    void eval_first_lease_with_witness(const std::int32_t* tokens, AcceptedWitness witness, void* context);
#endif
    void attend(Qwen*, Block&, int layer, std::int64_t pos, int rows);
    void store(Qwen*, Block&, std::int64_t pos, int rows);
#ifdef HERD_HACHI_PRIVATE_Q56_PRE_GATE
    // Linker-wrapper entry; validates the active original attention and
    // never changes the original native gate or destination.
    void tap_q56_pre_gate(float* acc,const float* gate,int n,int rows,int stride,
                         bool one_gate,void* stream) noexcept;
    // Borrowed host bytes are available only at the exact first frontier.
    const float* q56_pre_gate() const noexcept;
    void eval_q56_with_bank_witness(const std::int32_t*,kv::Digest model,kv::Digest rope,
                                    AcceptedWitness,void*);
    std::optional<FactorizedHeadBank::ReadLease> q56_bank_read() const;
#endif
#ifdef HERD_HACHI_PRIVATE_Q57_OBSERVATION
    struct Q57Observation {
        Q57NextRead::Vector stock_pre_gate;
        Q57SameSupport same_support;
#if defined(HERD_HACHI_PRIVATE_Q57_DEVICE_OBSERVATION) || defined(HERD_HACHI_PRIVATE_Q57_FACTOR_DEVICE_OBSERVATION)
        std::array<double,channels> detached_device;
#endif
#ifdef HERD_HACHI_PRIVATE_Q57_FACTOR_DEVICE_OBSERVATION
        q57_contract::RankOnePacket factor_source;
#endif
#ifdef HERD_HACHI_PRIVATE_Q57_PROJECTION_OBSERVATION
        std::array<float,q57_projection::cells> stock_projection,selected_projection;
#endif
    };
    Q57Observation eval_q57_singleton(const std::int32_t* token);
#endif
#ifdef HERD_HACHI_PRIVATE_Q57_PROJECTION_OBSERVATION
    // Both are reachable only inside the two exact private linker wraps.
    void after_q57_stock_gate(float*,const float*,int,int,int,bool,void*) noexcept;
    const float* select_q57_projection(const q57_projection::Call&) noexcept;
    void retire_q57_projection(const float* chosen) noexcept;
#endif
    const CaptureBridge& captured() const {
        if (invalid_ || active_) throw std::logic_error("Hachi observer capture unavailable");
        return bridge_;
    }
private:
#if defined(HERD_HACHI_PRIVATE_SINGLETON_DIAG) || defined(HERD_HACHI_PRIVATE_FIRST_LEASE_DIAG)
    void eval_impl(const std::int32_t*, int, bool, AcceptedWitness, void*);
#endif
    void check_runtime();
    void invalidate() noexcept { invalid_ = true; }
    Qwen& engine_;
    const unsigned experts_, anchor_;
    NativeAttention native_attend_;
    NativeStore native_store_;
    hipStream_t stream_;
    int device_ = -1;
    CaptureBridge bridge_;
    HipPublicationEvent event_;
    PublicationEventSlot<HipPublicationEvent> slot_{event_};
    float* norms_ = nullptr;
    float* host_ = nullptr;
    kv::Lease lease_{};
    int current_layer_ = -1;
    unsigned seen_ = 0;
    bool active_ = false, invalid_ = false, dma_in_flight_ = false, store_seen_ = false;
#ifdef HERD_HACHI_PRIVATE_Q56_PRE_GATE
    unsigned pre_gate_matches_=0;
    bool pre_gate_armed_=false,pre_gate_submitted_=false,pre_gate_verified_=false;
    std::optional<std::pair<kv::Digest,kv::Digest>> q56_requested_;
    std::optional<FactorizedHeadBank> q56_bank_;
    std::optional<kv::SeqKey> q56_bank_sequence_;
#endif
#ifdef HERD_HACHI_PRIVATE_Q57_OBSERVATION
    bool q57_armed_=false,q57_submitted_=false;
    unsigned q57_matches_=0;
    std::optional<Q57SameSupport> q57_same_support_;
#endif
#ifdef HERD_HACHI_PRIVATE_Q57_DEVICE_OBSERVATION
    q57_device::Provider q57_device_;
#elif defined(HERD_HACHI_PRIVATE_Q57_FACTOR_DEVICE_OBSERVATION)
#ifdef HERD_HACHI_PRIVATE_Q57_RESIDENT_DEVICE_OBSERVATION
    Q57ResidentAdapter q57_device_;
#else
    q57_factor_device::Provider q57_device_;
#endif
    std::optional<q57_contract::RankOnePacket> q57_factor_source_;
#endif
#if defined(HERD_HACHI_PRIVATE_Q57_DEVICE_OBSERVATION) || defined(HERD_HACHI_PRIVATE_Q57_FACTOR_DEVICE_OBSERVATION)
    std::optional<std::array<double,channels>> q57_device_result_;
    bool q57_device_ready_=false;
#endif
#ifdef HERD_HACHI_PRIVATE_Q57_PROJECTION_OBSERVATION
    q57_projection::Stage q57_projection_;
    std::optional<q57_projection::OneProjection> q57_choice_;
    std::optional<q57_projection::Stage::Proof> q57_projection_proof_;
    bool q57_projection_open_=false,q57_projection_lent_=false,q57_projection_retired_=false;
    unsigned q57_projection_calls_=0;
#endif
};
}  // namespace herd::hachiware::sage
