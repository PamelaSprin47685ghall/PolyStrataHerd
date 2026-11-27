// The binding's rules, as a pure function: no device, no engine, no Dobby. A
// binding that passes here still has to survive the device, but a binding that
// fails here would install and write rows the consumer cannot trust.
#include <dflash2/graph_capture.hpp>

#include <limits>

namespace herd::dflash2 {

// Recorded layers use at_; unrecorded layers can have a stale at_.
GraphPosition graph_position(bool recording, int64_t position, int rows) noexcept {
    if (rows < 1) return GraphPosition::invalid;
    if (recording) return GraphPosition::device;
    if (position < 0 || position > std::numeric_limits<int64_t>::max() - rows)
        return GraphPosition::invalid;
    return GraphPosition::host;
}

const char* binding_error_text(GraphBindingError error) noexcept {
    switch (error) {
        case GraphBindingError::none:
            return "the binding serves a graph";
        case GraphBindingError::no_storage:
            return "storage, tags, status and epoch must all be device addresses";
        case GraphBindingError::bad_capacity:
            return "capacity must be positive: it is the ring the slots are taken modulo";
        case GraphBindingError::bad_rows:
            return "rows must be 1..capacity: a recording is keyed by the row count it was made for";
        case GraphBindingError::bad_stride:
            return "position stride must be 2: the engine's at_ holds {position, turn(position)} a row";
    }
    return "unknown refusal";
}

const char* graph_install_error(bool already_bound, bool has_graphs) noexcept {
    if (already_bound) return "a graph capture is already bound";
    if (has_graphs) return "existing engine graphs do not contain the capture nodes";
    return nullptr;
}

GraphBindingError check_binding(const GraphBinding& binding, int rows) noexcept {
    if (binding.storage == nullptr || binding.tags == nullptr || binding.status == nullptr ||
        binding.epoch == nullptr)
        return GraphBindingError::no_storage;
    if (binding.capacity <= 0) return GraphBindingError::bad_capacity;
    if (rows < 1 || rows > binding.capacity) return GraphBindingError::bad_rows;
    if (binding.position_stride != 2) return GraphBindingError::bad_stride;
    return GraphBindingError::none;
}

}  // namespace herd::dflash2
