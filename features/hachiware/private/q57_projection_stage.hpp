#pragma once

#include "q57_projection_choice.hpp"
#include <hip/hip_runtime_api.h>
#include <optional>

namespace herd::hachiware::sage::q57_projection {

class Stage final {
public:
    using NativeGate=void (*)(float*,const float*,int,int,int,bool,void*);
    struct Proof {
        const float* detached;
        const float* audited_stock;
        const float* audited_candidate;
    };
    Stage()=default;
    Stage(const Stage&)=delete;
    Stage& operator=(const Stage&)=delete;
    ~Stage();
    bool open() noexcept;
    // Original full gate must already have been queued once. Reuse its
    // exact existing Q9 gate operand, never a host approximation.
    std::optional<Proof> after_stock_gate(const Call&, const float* stock_gate,
                const std::array<double,width>& candidate, NativeGate, int device) noexcept;
    bool can_preselect_stock() const noexcept {return !quarantined_ && !lent_;}
    // Only after the one projection has selected this input, before
    // calling actual Engine::lin. No subsequent stock fallback is legal.
    bool lend(const float* selected_input) noexcept;
    bool retire_after_projection(hipStream_t) noexcept;
private:
    struct Host;
    float* detached_=nullptr;
    Host* host_=nullptr;
    hipEvent_t writer_=nullptr,consumer_=nullptr;
    hipStream_t stream_=nullptr;
    int device_=-1;
    bool used_=false,ready_=false,lent_=false,retired_=false,quarantined_=false;
};

} // namespace herd::hachiware::sage::q57_projection
