#pragma once
#include "q57_resident_factor_state.hpp"
#include <hip/hip_runtime_api.h>

namespace herd::hachiware::sage::q57_resident {
using Vector=std::array<double,width>;
class Provider final {
public:
    Provider()=default;
    Provider(const Provider&)=delete;
    Provider& operator=(const Provider&)=delete;
    ~Provider();
    bool open(Scope base,const kv::Digest& model,const kv::Digest& rotary) noexcept;
    // The adapter cannot manufacture accepted native authority. The exact
    // same observed commit and immutable source qualification are required.
    bool publish(Scope next,Scope accepted,const kv::Digest& model,const kv::Digest& rotary,
                 const Factors&,hipStream_t) noexcept;
    std::optional<Token> lend(Scope,TokenId,hipStream_t) noexcept;
    std::optional<Vector> run(const Token&,const Query&) noexcept;
    bool release(const Token&) noexcept;
private:
    struct Result;
    std::optional<InputSlots> slots_;
    std::optional<Token> active_read_;
    Factors* resident_[2]{};
    Factors* upload_=nullptr;
    Query* device_query_=nullptr;
    Query* host_query_=nullptr;
    Result* device_result_=nullptr;
    Result* host_result_=nullptr;
    hipEvent_t writes_[2]{},read_=nullptr;
    kv::Digest model_{},rotary_{};
    int device_=-1,next_slot_=0;
    bool quarantined_=false,reader_retired_=false;
};
} // namespace herd::hachiware::sage::q57_resident
