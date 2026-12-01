#pragma once

// Optional portable-facing slot stays HIP-free; include this only in the
// private HIP producer translation unit.
#include "hachiware/publication_event_slot.hpp"

#include <hip/hip_runtime_api.h>
#include <limits>

namespace herd::hachiware::sage {

class HipPublicationEvent final {
public:
    HipPublicationEvent() noexcept = default;
    HipPublicationEvent(const HipPublicationEvent&) = delete;
    HipPublicationEvent& operator=(const HipPublicationEvent&) = delete;

    // The caller must arrange explicit close on the recorded device after
    // the slot and its consumers retire (or after independent error cleanup).
    // Destruction must not silently discard an undrained device operation.
    [[nodiscard]] bool open() noexcept {
        if (handle_ || hipGetDevice(&device_) != hipSuccess) return false;
        hipEvent_t created = nullptr;
        if (hipEventCreateWithFlags(&created, hipEventDisableTiming) != hipSuccess || !created) return false;
        handle_ = created;
        return true;
    }

    [[nodiscard]] bool close_drained() noexcept {
        int active;
        if (!handle_ || hipGetDevice(&active) != hipSuccess || active != device_ ||
            hipEventDestroy(handle_) != hipSuccess) return false;
        handle_ = nullptr;
        return true;
    }

    [[nodiscard]] bool record_system_scope(unsigned device, std::uintptr_t stream) noexcept {
        int active;
        if (!handle_ || !stream || device > static_cast<unsigned>(std::numeric_limits<int>::max()) ||
            static_cast<int>(device) != device_ || hipGetDevice(&active) != hipSuccess ||
            active != device_) return false;
        const auto real_stream = reinterpret_cast<hipStream_t>(stream);
        hipDevice_t stream_device;
        if (hipStreamGetDevice(real_stream, &stream_device) != hipSuccess || stream_device != device_)
            return false;
        return hipEventRecord(handle_, real_stream) == hipSuccess;
    }

    EventObservation query() noexcept {
        int active;
        if (!handle_ || hipGetDevice(&active) != hipSuccess || active != device_)
            return EventObservation::failed;
        const auto status = hipEventQuery(handle_);
        if (status == hipSuccess) return EventObservation::completed;
        if (status == hipErrorNotReady) return EventObservation::not_ready;
        return EventObservation::failed;
    }

private:
    hipEvent_t handle_ = nullptr;
    int device_ = -1;
};

} // namespace herd::hachiware::sage
