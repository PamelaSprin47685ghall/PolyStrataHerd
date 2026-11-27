#pragma once

#include <dflash2/graph_capture.hpp>
#include <dflash2/window_capture.hpp>

namespace herd::dflash2 {

// Device buffers and this object must outlive every graph that refers to them.
// All graph launches and begin/finish calls must be serialized on one stream.
// Zero device epoch disables recorded capture nodes between windows.
class GraphWindowDevice {
public:
    explicit GraphWindowDevice(const GraphBinding& binding);
    GraphWindowDevice(const GraphWindowDevice&) = delete;
    GraphWindowDevice& operator=(const GraphWindowDevice&) = delete;
    GraphWindowControl control() noexcept;

private:
    static bool begin(void*, uint64_t, void*, std::string*);
    static bool finish(void*, void*, std::string*);
    GraphBinding binding_;
    uint64_t epoch_ = 0; // remains alive until the stream has consumed the copy
};

}  // namespace herd::dflash2
