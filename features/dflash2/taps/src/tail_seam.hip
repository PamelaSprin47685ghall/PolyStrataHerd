#include <dflash2/tail_seam.hpp>
#include <dflash2/passive_capture.hpp>
#include <qwen35.hpp>
#include <hip/hip_runtime.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace herd::dflash2 {
namespace {
using strata::poly::Qwen35;
using strata::poly::Layer;
using Tail = void (*)(Qwen35*, Layer&, int, int);

void* original = nullptr;
Qwen35* bound_engine = nullptr;
PassiveCapture* capture = nullptr;

[[noreturn]] void fail(const char* message) noexcept {
    std::fprintf(stderr, "DFlash2 tail capture: %s\n", message);
    std::abort();
}

void check(hipError_t error, const char* message) noexcept {
    if (error != hipSuccess) {
        std::fprintf(stderr, "DFlash2 tail capture: %s: %s\n", message,
                     hipGetErrorString(error));
        std::abort();
    }
}

// One tag, one thread. The tag is the only thing that makes a row readable: a
// reader that sees this position and epoch knows the copy of that row is
// ordered before the tag on the same stream.
__global__ void tag_kernel(TapTag* tag, int64_t position, uint64_t epoch) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *tag = TapTag{position, epoch};
}

void tail(Qwen35* e, Layer& layer, int il, int rows) {
    auto fn = reinterpret_cast<Tail>(original);
    if (!fn) fail("missing layer_tail trampoline");
    fn(e, layer, il, rows);

    if (e != bound_engine || !capture || !capture->armed()) return;
    // step() may mix sequences, and halves may shift rows independently of pos_.
    // Neither layout has a contiguous mapping described by pos_ + row.
    if (e->opt_.graphs || e->recording_ || e->in_step_ || e->halves_ ||
        e->split_ || e->lo_ != 0 || e->hi_ != e->n_layer_ ||
        e->n_embd_ != kTapWidth || rows < 1 || e->pos_ < 0 ||
        e->pos_ > std::numeric_limits<int64_t>::max() - rows)
        fail("unsupported engine state during armed capture");
    const int tap = tap_index(il + 1);
    if (tap < 0) return;
    const uint64_t epoch = capture->current().epoch;
    if (epoch == 0) return;

    auto stream = reinterpret_cast<hipStream_t>(e->st_);
    const int64_t first = e->pos_;
    const std::size_t row_bytes = std::size_t(e->n_embd_) * sizeof(float);
    for (int row = 0; row < rows; ++row) {
        const int64_t position = first + row;
        const TapWrite w = capture->reserve(tap, position, epoch);
        if (!w.writes()) continue;
        check(hipMemcpyAsync(w.dst, e->r_ + std::size_t(row) * std::size_t(e->n_embd_),
                             row_bytes, hipMemcpyDeviceToDevice, stream), "enqueue row copy");
        tag_kernel<<<1, 32, 0, stream>>>(w.tag, position, epoch);
        check(hipGetLastError(), "enqueue tag");
    }
}
}  // namespace

void* tail_replacement() noexcept { return reinterpret_cast<void*>(&tail); }
void** original_slot() noexcept { return &original; }

bool set_tail_capture(Qwen35* const e, PassiveCapture* const c) noexcept {
    if (!e && !c) {
        bound_engine = nullptr;
        capture = nullptr;
        return true;
    }
    if (!e || !c || !original || e->opt_.graphs || e->split_ || e->in_step_ ||
        e->recording_ || e->halves_ || e->n_embd_ != kTapWidth || e->n_layer_ != 40 ||
        e->lo_ != 0 || e->hi_ != e->n_layer_)
        return false;
    bound_engine = e;
    capture = c;
    return true;
}
}  // namespace herd::dflash2
