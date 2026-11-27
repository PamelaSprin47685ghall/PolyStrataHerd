// Capture a layer's hidden rows while the layer is graph-recorded.
//
// step() records a layer's body and calls layer_tail() on the host (engine.cpp
// 7773-7923 in the batch path, 7299-7313 in the single-row path). A recording
// therefore runs this hook once; every later replay launches only the captured
// nodes. Two consequences follow, and both are why this file exists rather than
// reusing tail_seam.hip:
//
//   1. The hook must not use host state that changes between launches. The
//      step() fills at_ only for replay. A recorded or run_direct launch reads
//      that buffer; an ordinary direct launch uses the current host pos_ instead.
//   2. The destination must be computed on the device. The ring slot is
//      `position % capacity`, which capture_kernel already computes from the
//      device position, so the recorded node writes the slot that belongs to the
//      position it actually runs at.
//
// The epoch is a device word for the same reason. It is the consumer's, never
// this file's: a generation this hook wrote from the host would be frozen at
// record time.
//
// A launch refusal terminates the process: a missing layer tap cannot safely be
// treated as a lower acceptance rate. Device-side validation records status for
// the eventual consumer; that consumer is not wired into production yet.
#include <dflash2/graph_capture.hpp>

#include <qwen35.hpp>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>

namespace herd::dflash2 {
namespace {

using strata::poly::Engine;
using strata::poly::Qwen35;
using strata::poly::Layer;
using Tail = void (*)(Qwen35*, Layer&, int, int);

// One binding for the process: the engine keeps a single tail hook, and a second
// engine would need its own image of this binary.
GraphBinding g_binding;
Qwen35* g_engine = nullptr;
void* g_original = nullptr;
std::atomic<bool> g_armed{false};
std::atomic<unsigned long> g_launches{0};
std::atomic<unsigned long> g_refused{0};

[[noreturn]] void die(const char* message) noexcept {
    std::fprintf(stderr, "DFlash2 graph capture: %s\n", message);
    std::abort();
}

void tail(Qwen35* e, Layer& layer, int il, int rows) {
    auto fn = reinterpret_cast<Tail>(g_original);
    if (!fn) die("missing layer_tail trampoline");
    // The layer body runs first: the tap reads the rows this layer just wrote,
    // and the copy has to be ordered after them on the same stream. Everything
    // this hook launches therefore lands after the recorded work in the graph.
    fn(e, layer, il, rows);

    if (!g_armed.load(std::memory_order_acquire) || e != g_engine) return;
    const int tap = tap_index(il + 1);
    if (tap < 0) return;
    // Rows of one call are contiguous in r_ only when the engine runs one
    // stream; a lanes>1 stream would read another stream's row as this one's.
    if (rows < 1 || rows > g_binding.capacity || e->n_embd_ != kTapWidth ||
        e->streams() != 1 || e->at_ == nullptr || e->in_step_ || e->halves_ || e->split_) {
        g_refused.fetch_add(1, std::memory_order_relaxed);
        die("unsupported engine state during capture");
    }
    const GraphPosition position = graph_position(e->recording_, e->pos_, rows);
    if (position == GraphPosition::invalid) {
        g_refused.fetch_add(1, std::memory_order_relaxed);
        die("invalid position during capture");
    }
    const bool recorded = position == GraphPosition::device;
    try {
        capture_tap(e->r_, g_binding.storage, g_binding.tags, g_binding.capacity, il + 1,
                    recorded ? 0 : e->pos_,
                    recorded ? reinterpret_cast<const int64_t*>(e->at_) : nullptr,
                    g_binding.position_stride, rows, /*epoch=*/0, g_binding.epoch,
                    g_binding.status, e->st_);
        g_launches.fetch_add(1, std::memory_order_relaxed);
    } catch (...) {
        // A host-side rejection here means the launch never reached the stream,
        // so this layer has no tap and the fault has to be visible: the consumer
        // waits on a tag that will not change. Say so instead of drafting from
        // the previous generation's rows.
        std::fprintf(stderr, "DFlash2 graph capture: layer %d refused its rows\n", il);
        g_refused.fetch_add(1, std::memory_order_relaxed);
        die("capture launch failed");
    }
}

}  // namespace

void* graph_tail_replacement() noexcept { return reinterpret_cast<void*>(&tail); }
void** graph_original_slot() noexcept { return &g_original; }

bool install_graph_capture(Engine& engine, const GraphBinding& binding, std::string* why) {
    const auto fail = [why](const char* text) {
        if (why != nullptr) *why = text;
        return false;
    };
    auto* const e = dynamic_cast<Qwen35*>(&engine);
    if (e == nullptr) return fail("the engine is not a Qwen35");
    // A graph captured before the hook lacks its tap nodes. Rebinding is equally
    // unsafe: existing nodes retain the first binding's device addresses.
    if (const char* error = graph_install_error(
            g_armed.load(std::memory_order_acquire), !e->graphs_.empty()))
        return fail(error);
    // The engine must be the single-card, single-stream shape the binding
    // describes. Recording is deliberately not refused: that is the state this
    // hook is for.
    if (e->n_embd_ != kTapWidth || e->n_layer_ != 40 || e->lo_ != 0 ||
        e->hi_ != e->n_layer_)
        return fail("capture needs the full 40-layer Qwen35 on one card");
    if (e->split_ || e->halves_ || e->in_step_)
        return fail("the engine is splitting or already inside a step");
    if (e->streams() != 1) return fail("capture needs one stream: at_ is stride 2 only then");
    if (e->at_ == nullptr) return fail("the engine has no device position buffer");
    // The trampoline is the caller's to store, and the hook needs it before the
    // first launch. Arming without it would make the first layer_tail abort the
    // process from inside the engine's own layer loop, which reads as a crash in
    // upstream rather than as the mis-ordered install it is. Both an empty slot
    // and one that already points at this replacement are refused: only the
    // engine's original entry may be saved here, or the hook would call itself.
    void* const saved = *graph_original_slot();
    if (saved == nullptr)
        return fail("the layer_tail trampoline was not stored before installing: the first "
                    "launch would abort inside the engine's layer loop");
    if (saved == reinterpret_cast<void*>(&tail))
        return fail("the trampoline slot points at this replacement, so the hook would call "
                    "itself");
    const int rows = std::max(e->max_rows(), 1);
    const GraphBindingError bad = check_binding(binding, rows);
    if (bad != GraphBindingError::none) return fail(binding_error_text(bad));
    g_binding = binding;
    g_engine = e;
    g_armed.store(true, std::memory_order_release);
    return true;
}

void uninstall_graph_capture() noexcept {
    g_armed.store(false, std::memory_order_release);
    g_engine = nullptr;
    g_binding = GraphBinding{};
}

bool graph_capture_live() noexcept { return g_armed.load(std::memory_order_acquire); }

GraphCaptureStats graph_capture_stats() noexcept {
    GraphCaptureStats stats;
    stats.launches = g_launches.load(std::memory_order_relaxed);
    stats.refused = g_refused.load(std::memory_order_relaxed);
    return stats;
}

}  // namespace herd::dflash2
