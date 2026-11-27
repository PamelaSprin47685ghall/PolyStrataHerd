#pragma once
#include <cstdint>
#include <dflash2/taps.hpp>
#include <string>

namespace strata::poly { class Engine; }

namespace herd::dflash2 {

// The tap capture that survives graph replay.
//
// Why the two host hooks cannot do it: step() calls layer_head()/layer_tail() on
// the host and records the layer body around them (engine.cpp:7299-7313,
// 7773-7923), so a recording runs the hook exactly once, at record time, and a
// replay runs only the device nodes it captured. A hook that computes a
// destination from host state therefore bakes the record-time destination into
// the replay, and every later launch at a different position writes the wrong
// slot. That is why engine_capture.cpp and tail_seam.hip refuse e->recording_:
// refusing is correct for a host-side copy.
//
// Graph launches use device positions; an ordinary direct call uses pos_.
// The epoch comes from a device word, so replay does not freeze it. Graph
// arguments are stable addresses, and capacity/layer/nrows are constants of the key, which
// already holds nrows. capture_tap() has carried the device forms
// (positions/position_stride/device_epoch) since it was written; nothing here
// invents one.
//
// The binding states what the hook may assume:
//   * storage/tags/status/epoch are fixed device addresses, all alive for as
//     long as the engine can replay a recording that names them. The engine
//     destroys recordings on its own schedule (trim_step_graphs, reset,
//     invalidate), so the buffers must outlive the engine's last replay, not the
//     next call;
//   * capacity is the ring size, and a ring row is overwritten once its slot
//     comes round again, so the consumer must read a row before capacity more
//     positions pass;
//   * rows <= capacity and rows == the row count of every call the hook serves
//     (a recording is keyed by row count, and a mismatch would write rows the
//     key did not describe).
struct GraphBinding {
    float* storage = nullptr;     // [capacity, kTapLayers, kTapWidth]
    TapTag* tags = nullptr;       // [capacity, kTapLayers]
    uint32_t* status = nullptr;   // one device word, zeroed before each call
    uint64_t* epoch = nullptr;    // one device word, the capture generation
    int capacity = 0;
    int position_stride = 2;      // at_ holds {position, turn(position)} a row
};

// Why this binding cannot serve a graph, or `none`. Pure: it reads the binding
// and the shape of the call, never a device. A binding that fails here would
// otherwise install and write wrong rows silently, which is a stale draft, not
// a crash: the one failure mode this feature must not have.
enum class GraphBindingError : uint8_t {
    none = 0,
    no_storage,        // storage, tags, status or epoch is null
    bad_capacity,      // capacity is not a power-of-two-independent positive
    bad_rows,          // rows < 1 or rows > capacity
    bad_stride,        // position stride is not 2: at_ is {position, turn}
};

// A recorded or run_direct layer reads positions from at_; a direct layer
// instead uses the host position because the engine does not fill at_.
enum class GraphPosition : uint8_t { device, host, invalid };
GraphPosition graph_position(bool recording, int64_t position, int rows) noexcept;

const char* binding_error_text(GraphBindingError error) noexcept;

// `rows` is the row count of the call the hook will serve.
GraphBindingError check_binding(const GraphBinding& binding, int rows) noexcept;

// Existing graph nodes cannot be retrofitted or redirected to another buffer.
// Returns null only when a fresh binding can be installed safely.
const char* graph_install_error(bool already_bound, bool has_graphs) noexcept;

// Installs the replacement at Qwen35::layer_tail. The caller stores the
// trampoline in original_slot() before any call; a null trampoline makes every
// launch refuse, never fall back to a host guess. `why` receives the refusal.
// Refuses an engine that has no device position buffer or more than one stream,
// because the binding's stride describes one row of one stream.
bool install_graph_capture(strata::poly::Engine& engine, const GraphBinding& binding, std::string* why);

// Stops capturing. Recordings already made keep naming the buffers, so the
// caller releases them only after the engine has dropped its recordings.
void uninstall_graph_capture() noexcept;
bool graph_capture_live() noexcept;

// Counts the launches that wrote rows and the ones that refused. A refused
// launch sets a bit in the binding's status word, which the consumer reads with
// the rows: the count here is for the operator, the status word is for
// correctness.
struct GraphCaptureStats {
    unsigned long launches = 0;
    unsigned long refused = 0;
};
GraphCaptureStats graph_capture_stats() noexcept;

void* graph_tail_replacement() noexcept;
void** graph_original_slot() noexcept;

}  // namespace herd::dflash2
