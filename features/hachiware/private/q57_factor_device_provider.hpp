#pragma once

#include "q57_factor_packet.hpp"
#include <hip/hip_runtime_api.h>

namespace herd::hachiware::sage::q57_factor_device {
using Source=q57_contract::RankOnePacket;
using Vector=std::array<double,q57_contract::width>;
struct OutputReceipt {
    double values[q57_contract::width];
    unsigned status;
};
static_assert(sizeof(OutputReceipt)==2056);

class Provider final {
public:
    Provider()=default;
    Provider(const Provider&)=delete;
    Provider& operator=(const Provider&)=delete;
    ~Provider();
    bool open() noexcept;
    // One bounded system-fenced packet, no stock destination. Caller
    // holds exact immutable retained+pending-self loan until completion.
    std::optional<Vector> run(const Source&,hipStream_t,int device) noexcept;
    bool retired_rejection() const noexcept {return retired_rejection_;}
private:
    struct Packet;
    Packet* device_=nullptr;
    Packet* host_=nullptr;
    hipEvent_t event_=nullptr;
    int device_id_=-1;
    bool used_=false,quarantined_=false,retired_rejection_=false;
};
} // namespace herd::hachiware::sage::q57_factor_device
