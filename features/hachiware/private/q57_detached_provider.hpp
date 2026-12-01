#pragma once

#include <hip/hip_runtime_api.h>
#include <array>
#include <optional>

namespace herd::hachiware::sage::q57_device {

inline constexpr int width=256,retained=8;
// Detached and layer-agnostic. The caller must qualify owner/epoch/lease and
// hold the immutable bank borrow through completion. No native destination.
struct Source {
    float query[width],self_key[width],self_value[width];
    double key[retained][width],value[retained][width]; // bank's original materialized precision
};
using Result=std::array<double,width>;
class Provider final {
public:
    Provider()=default;
    Provider(const Provider&)=delete;
    Provider& operator=(const Provider&)=delete;
    ~Provider();
    bool open() noexcept; // one device/pinned packet pair + one system-scope event
    std::optional<Result> run(const Source&,hipStream_t,int device) noexcept;
private:
    struct Packet;
    Packet* device_=nullptr;
    Packet* host_=nullptr;
    hipEvent_t event_=nullptr;
    int device_id_=-1;
    bool used_=false,quarantined_=false;
};

} // namespace herd::hachiware::sage::q57_device
