#include <dflash2/graph_window_device.hpp>

#include <hip/hip_runtime.h>

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace herd::dflash2 {

GraphWindowDevice::GraphWindowDevice(const GraphBinding& binding) : binding_(binding) {
    const GraphBindingError error = check_binding(binding_, 1);
    if (error != GraphBindingError::none) throw std::invalid_argument(binding_error_text(error));
    const hipError_t init = hipMemset(binding_.epoch, 0, sizeof(uint64_t));
    if (init != hipSuccess)
        throw std::runtime_error(std::string("disabling graph capture: ") + hipGetErrorString(init));
}

GraphWindowControl GraphWindowDevice::control() noexcept {
    return {this, &GraphWindowDevice::begin, &GraphWindowDevice::finish};
}

bool GraphWindowDevice::begin(void* context, uint64_t epoch, void* stream, std::string* why) {
    auto& self = *static_cast<GraphWindowDevice*>(context);
    auto hip_stream = reinterpret_cast<hipStream_t>(stream);
    self.epoch_ = epoch;
    hipError_t error = hipMemsetAsync(self.binding_.status, 0, sizeof(uint32_t), hip_stream);
    if (error == hipSuccess)
        error = hipMemcpyAsync(self.binding_.epoch, &self.epoch_, sizeof(self.epoch_),
                               hipMemcpyHostToDevice, hip_stream);
    if (error == hipSuccess) error = hipStreamSynchronize(hip_stream);
    if (error == hipSuccess) return true;
    // Even a partially queued begin may reference this object's host word.
    (void)hipStreamSynchronize(hip_stream);
    // A partial begin may already have published the epoch. Do not return
    // while replay could still write under that abandoned generation.
    if (hipMemsetAsync(self.binding_.epoch, 0, sizeof(uint64_t), hip_stream) != hipSuccess ||
        hipStreamSynchronize(hip_stream) != hipSuccess) std::abort();
    if (why) *why = std::string("initializing graph epoch/status: ") + hipGetErrorString(error);
    return false;
}

bool GraphWindowDevice::finish(void* context, void* stream, std::string* why) {
    auto& self = *static_cast<GraphWindowDevice*>(context);
    auto hip_stream = reinterpret_cast<hipStream_t>(stream);
    uint32_t status = 0;
    // Ordered after all graph launches, before any subsequent launch on this
    // stream. If disabling fails, there is no safe way to reuse the buffers.
    if (hipMemsetAsync(self.binding_.epoch, 0, sizeof(uint64_t), hip_stream) != hipSuccess ||
        hipStreamSynchronize(hip_stream) != hipSuccess) std::abort();
    hipError_t error = hipMemcpyAsync(&status, self.binding_.status, sizeof(status),
                                      hipMemcpyDeviceToHost, hip_stream);
    if (error == hipSuccess) error = hipStreamSynchronize(hip_stream);
    else (void)hipStreamSynchronize(hip_stream);
    if (error != hipSuccess) {
        if (why) *why = std::string("reading graph status: ") + hipGetErrorString(error);
        return false;
    }
    if (status != 0) {
        if (why) *why = "device capture status " + std::to_string(status);
        return false;
    }
    return true;
}

}  // namespace herd::dflash2
