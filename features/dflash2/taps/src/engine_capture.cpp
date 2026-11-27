#include <dflash2/engine_capture.hpp>
#include <qwen35.hpp>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace herd::dflash2 {
namespace {
using strata::poly::Engine;
using strata::poly::Qwen35;
using strata::poly::Layer;
using Tail = void (*)(Qwen35*, Layer&, int, int);
void* original = nullptr;
struct Active {
    Qwen35* engine;
    float* storage;
    TapTag* tags;
    int capacity;
    int rows;
    int64_t position;
    uint64_t epoch;
    uint32_t* status;
    bool windowed;
    unsigned mask = 0;
    // Invariant failures are recorded, never thrown: the layer tail runs inside
    // the engine's own layer loop, so an exception there would unwind through a
    // stack that expects to keep computing and leave the engine inconsistent.
    // The window finishes normally and the caller raises the fault afterwards.
    // `fault` points either at a string literal or at `detail`, which lives as
    // long as this state; never at an exception's what(), which dies with it.
    const char* fault = nullptr;
    char detail[160] = {};
};
thread_local Active* active = nullptr;

void tail(Qwen35* e, Layer& layer, int il, int rows) {
    auto fn = reinterpret_cast<Tail>(original);
    if (!fn) throw std::logic_error("DFlash2 capture: missing layer_tail trampoline");
    Active* a = active;
    if (!a) { fn(e, layer, il, rows); return; }
    const int index = tap_index(il + 1);
    if (!a->fault && (e != a->engine || rows != a->rows || e->in_step_ ||
                      e->recording_ || e->windowed_ != a->windowed || e->pos_ != a->position ||
                      e->n_embd_ != kTapWidth))
        a->fault = "incompatible engine or window";
    else if (!a->fault && index >= 0 && (a->mask & (1u << index)))
        a->fault = "layer visited twice";
    fn(e, layer, il, rows);
    if (index < 0 || a->fault) return;
    try {
        capture_tap(e->r_, a->storage, a->tags, a->capacity, il + 1, a->position,
                    nullptr, 1, rows, a->epoch, nullptr, a->status, e->st_);
    } catch (const std::exception& error) {
        // Host-side rejection of the tap launch. The window keeps computing and
        // reports the fault, so a mis-sized consumer buffer never half-captures.
        // Copy the text: the exception's what() dies with the exception.
        std::snprintf(a->detail, sizeof(a->detail), "%s", error.what());
        a->fault = a->detail;
        return;
    }
    a->mask |= 1u << index;
}
void check(hipError_t e, const char* op) {
    if (e != hipSuccess) throw std::runtime_error(std::string("DFlash2 capture: ") + op + ": " + hipGetErrorString(e));
}
}
void* tail_replacement() noexcept { return reinterpret_cast<void*>(&tail); }
void** original_slot() noexcept { return &original; }
namespace {
void capture_rows(Engine& engine, const int32_t* tokens, int count,
                  float* storage, TapTag* tags, int capacity,
                  uint64_t epoch, uint32_t* status, bool windowed, bool want_logits) {
    auto* e = dynamic_cast<Qwen35*>(&engine);
    if (!original || !e || !tokens || !storage || !tags || !status || count < 1 ||
        capacity < count || active || e->opt_.graphs || e->split_ || e->in_step_ ||
        e->n_embd_ != kTapWidth || e->n_layer_ != 40 || e->lo_ != 0 ||
        e->hi_ != e->n_layer_ || e->pos_ < 0)
        throw std::invalid_argument("DFlash2 capture: requires installed seam and single-card non-graph Qwen35");
    int device = -1;
    check(hipGetDevice(&device), "get current device");
    if (device != e->device_ || e->win_ != 0 || e->windowed_ || e->recording_ ||
        e->halves_ ||
        count > (windowed ? e->max_window() : e->max_rows()) ||
        e->pos_ > e->opt_.max_context - int64_t(count) ||
        (windowed && count > 1 && !e->card_routes()))
        throw std::invalid_argument("DFlash2 capture: wrong device, unsettled or halved window, position or scheduler");
    for (int i = 0; i < count; ++i)
        if (tokens[i] < 0 || tokens[i] >= e->n_vocab_)
            throw std::invalid_argument("DFlash2 capture: invalid token");
    auto stream = reinterpret_cast<hipStream_t>(e->st_);
    Active state{e, storage, tags, capacity, count, e->pos_, epoch, status, windowed};
    struct Guard { Active*& slot; ~Guard() { slot = nullptr; } } guard{active};
    active = &state;
    try {
        check(hipMemsetAsync(status, 0, sizeof(*status), stream), "clear status");
        if (windowed) e->window(tokens, count);
        else e->eval(tokens, count, want_logits);
        if (state.fault)
            throw std::runtime_error(std::string("DFlash2 capture: ") + state.fault +
                                     "; reset engine");
        if (state.mask != 0xffu)
            throw std::runtime_error("DFlash2 capture: not all eight layers visited; reset engine");
        uint32_t host_status = 0;
        check(hipMemcpyAsync(&host_status, status, sizeof(host_status), hipMemcpyDeviceToHost, stream), "read status");
        check(hipStreamSynchronize(stream), "synchronize status");
        if (host_status) throw std::runtime_error("DFlash2 capture: device rejected positions; reset engine");
    } catch (...) {
        // A failed window can still have queued captures. Drain the same stream
        // before unwinding; if it cannot be drained the caller must retain all
        // device buffers until its own recovery has synchronized the device.
        (void)hipStreamSynchronize(stream);
        throw;
    }
}
} // namespace
void capture_window_rows(Engine& engine, const int32_t* tokens, int count,
                         float* storage, TapTag* tags, int capacity,
                         uint64_t epoch, uint32_t* status) {
    capture_rows(engine, tokens, count, storage, tags, capacity, epoch, status, true, true);
}
void capture_eval_rows(Engine& engine, const int32_t* tokens, int count, bool want_logits,
                       float* storage, TapTag* tags, int capacity,
                       uint64_t epoch, uint32_t* status) {
    capture_rows(engine, tokens, count, storage, tags, capacity, epoch, status, false, want_logits);
}
void capture_prefill_eval(Engine& engine, const int32_t* tokens, int count,
                          int chunk_rows, float* storage, TapTag* tags, int capacity,
                          uint64_t epoch, uint32_t* status) {
    if (!tokens || count < 1 || chunk_rows < 1 || capacity < count || epoch == 0)
        throw std::invalid_argument("DFlash2 prefill: invalid tokens, shape or epoch");
    if (chunk_rows > engine.max_rows())
        throw std::invalid_argument("DFlash2 prefill: chunk exceeds max_rows");
    for (int offset = 0; offset < count;) {
        const int remaining = count - offset;
        const int rows = remaining < chunk_rows ? remaining : chunk_rows;
        capture_eval_rows(engine, tokens + offset, rows, false, storage, tags,
                          capacity, epoch, status);
        offset += rows;
    }
}
void capture_window(Engine& engine, int32_t token, float* storage, TapTag* tags,
                    int capacity, uint64_t epoch, uint32_t* status) {
    capture_window_rows(engine, &token, 1, storage, tags, capacity, epoch, status);
}

namespace {
// The armed state must outlive the two calls, so it is thread-local storage
// rather than the stack frame capture_rows uses.
thread_local Active armed_state;
thread_local bool armed_live = false;

bool refuse(std::string* why, const char* text) noexcept {
    if (why == nullptr) return false;
    try { *why = text; } catch (...) {}
    return false;
}
// A refusal that a later round can lift: it names the state of the moment, not
// a property of the image or the buffers.
bool refuse_retry(std::string* why, bool* retryable, const char* text) noexcept {
    if (retryable != nullptr) *retryable = true;
    return refuse(why, text);
}
} // namespace

bool rows_armed() noexcept { return armed_live; }

bool arm_rows(Engine& engine, ArmSpec spec, float* storage, TapTag* tags, int capacity,
              uint32_t* status, std::string* why, bool* retryable) noexcept {
    if (retryable != nullptr) *retryable = false;
    if (!original) return refuse(why, "the layer-tail seam is not installed");
    auto* e = dynamic_cast<Qwen35*>(&engine);
    if (!e || !storage || !tags || !status || spec.count < 1 || capacity < spec.count)
        return refuse(why, "invalid engine, buffers, count or capacity");
    if (armed_live || active) return refuse(why, "a capture is already armed");
    if (spec.epoch == 0) return refuse(why, "capture epoch must be nonzero");
    if (e->opt_.graphs || e->split_ || e->in_step_ || e->n_embd_ != kTapWidth ||
        e->n_layer_ != 40 || e->lo_ != 0 || e->hi_ != e->n_layer_ || e->pos_ < 0)
        return refuse(why, "requires the single-card non-graph Qwen35");
    if (e->win_ != 0 || e->windowed_ || e->recording_ || e->halves_)
        return refuse_retry(why, retryable, "the engine has an outstanding window or is recording");
    if (spec.count > (spec.windowed ? e->max_window() : e->max_rows()) ||
        e->pos_ > e->opt_.max_context - int64_t(spec.count))
        return refuse_retry(why, retryable, "window or position outside the engine capacity");
    // The expert path moves onto the card while the first requests run, so this
    // is a state of the moment: the same window arms once all_cached() turns
    // true. Disabling here cost the whole module on a 46-slot shortfall.
    if (spec.windowed && spec.count > 1 && !e->card_routes())
        return refuse_retry(why, retryable, "multi-row windows need the expert path on the card");
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess || device != e->device_)
        return refuse(why, "the capture does not run on the engine's device");
    auto stream = reinterpret_cast<hipStream_t>(e->st_);
    // A stale success bit from an earlier call would let a rejected batch look
    // like a captured one, so the word is cleared before the caller's call.
    if (hipMemsetAsync(status, 0, sizeof(*status), stream) != hipSuccess)
        return refuse(why, "could not clear the capture status");
    armed_state = Active{e, storage, tags, capacity, spec.count, e->pos_, spec.epoch, status,
                         spec.windowed};
    armed_live = true;
    active = &armed_state;
    if (why != nullptr) { try { why->clear(); } catch (...) {} }
    return true;
}

bool disarm_rows(uint32_t* status, std::string* why) noexcept {
    if (!armed_live || active != &armed_state) return refuse(why, "no capture is armed");
    Active* a = &armed_state;
    active = nullptr;
    armed_live = false;
    // Drain queued writes even when capture failed. The caller may release the
    // buffers after this function returns.
    auto stream = reinterpret_cast<hipStream_t>(a->engine->st_);
    if (hipStreamSynchronize(stream) != hipSuccess)
        return refuse(why, "the capture stream failed to synchronize; retain the buffers until device recovery");
    if (a->fault) return refuse(why, a->fault);
    if (a->mask != 0xffu) return refuse(why, "not all eight layers were visited");
    if (status != a->status) return refuse(why, "status pointer changed while armed");
    uint32_t host_status = 0;
    if (hipMemcpy(&host_status, status, sizeof(host_status), hipMemcpyDeviceToHost) != hipSuccess)
        return refuse(why, "could not read the capture status");
    if (host_status) return refuse(why, "the device rejected a tap position");
    if (why != nullptr) { try { why->clear(); } catch (...) {} }
    return true;
}
}
