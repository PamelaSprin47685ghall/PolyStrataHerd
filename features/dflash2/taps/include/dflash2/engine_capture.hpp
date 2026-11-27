#pragma once
#include <cstdint>
#include <string>
#include <dflash2/taps.hpp>
namespace strata::poly { class Engine; }
namespace herd::dflash2 {
// Test-harness-only adapter for pinned Qwen35. Install the returned replacement
// at Qwen35::layer_tail and store its trampoline in original_slot() before use.
// A successful call leaves an ordinary Engine::window outstanding: caller must
// call Engine::keep() before any other use. The caller selects the engine's
// device and holds exclusive access to the engine and capture buffers.
// Only non-graph, single-card Qwen35 is supported, with the expert path on the
// card and the upstream half-window scheduler disabled. An outstanding window is
// rejected. Device buffers must remain alive until the stream is synchronized,
// including on error; the adapter attempts to drain it on exceptions, but cannot
// guarantee completion if HIP itself reports a synchronization failure.
// A failed invariant inside the layer loop is recorded, not thrown: the window
// still computes to completion and the fault is raised by this call, so the
// engine is left either clean or uniformly dirty and never half-captured.
void* tail_replacement() noexcept;
void** original_slot() noexcept;
// Captures all rows of one verification window into a separate scratch ring.
// `capacity` must be at least count, and the scratch buffers must not alias
// committed context: rejected candidates and ring wrap can overwrite it.
// After keep(n), only positions [start, start+n) belong to committed history;
// the caller must copy those rows to its committed store before reuse. An
// exception can leave the engine dirty, so reset it before another operation.
// Multi-row windows require all experts to use the card path; this refuses
// the upstream half-window scheduler, which runs tails on different threads.
void capture_window_rows(strata::poly::Engine& engine, const int32_t* tokens, int count,
                         float* storage, TapTag* tags, int capacity, uint64_t epoch,
                         uint32_t* status);
// Capture a contiguous prompt chunk through Engine::eval, advancing its position
// and optionally computing logits for its last token. This is an explicit
// adapter, not a hook on Engine::read: callers own cancellation, checkpoints,
// prompt reuse and the lifetime of the captured ring. As with the window
// adapter, any exception requires engine reset and safe buffer synchronization.
void capture_eval_rows(strata::poly::Engine& engine, const int32_t* tokens, int count,
                       bool want_logits, float* storage, TapTag* tags, int capacity,
                       uint64_t epoch, uint32_t* status);
// Read-free prefill alternative: evaluate sequential chunks and capture each row.
// This does not implement Engine::read marks, cancellation or cached-prefix
// restoration. On failure the engine may have advanced; reset it before reuse.
// All buffers must remain valid until queued work is drained.
void capture_prefill_eval(strata::poly::Engine& engine, const int32_t* tokens,
                          int count, int chunk_rows, float* storage, TapTag* tags,
                          int capacity, uint64_t epoch, uint32_t* status);
void capture_window(strata::poly::Engine& engine, int32_t token, float* storage,
                    TapTag* tags, int capacity, uint64_t epoch, uint32_t* status);

// Passive capture for a call the caller owns.
//
// The adapters above drive the engine themselves, so they cover only the call
// they make. Production prefill and decode call Engine::eval and
// Engine::window from their own round; this pair arms the same layer-tail seam
// for that call instead of making one. `arm_rows` validates every precondition
// the tail hook relies on and refuses rather than half-capturing; the caller
// runs exactly one eval/window and then calls `disarm_rows`, which requires all
// eight layers to have been visited and reports a device rejection through
// `status`. A refusal leaves no armed state behind. Only non-graph, single-card
// Qwen35 with the expert path on the card is accepted, as for the adapters.
struct ArmSpec {
    int count;
    bool windowed;
    uint64_t epoch;
};
/// `retryable`, when given, is set on a refusal that names a condition of the
/// moment - the experts are still arriving on the card, a window is open, or
/// the block is past the engine's capacity. The same call can succeed in a
/// later round, so a caller must skip that round's rows instead of disabling
/// the capture. Every other refusal is final.
bool arm_rows(strata::poly::Engine& engine, ArmSpec spec, float* storage, TapTag* tags,
              int capacity, uint32_t* status, std::string* why,
              bool* retryable = nullptr) noexcept;
bool disarm_rows(uint32_t* status, std::string* why) noexcept;
bool rows_armed() noexcept;
}
