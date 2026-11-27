#include <dflash2/draft_output.hpp>
#include <dflash2/gguf_provider.hpp>
#include <engine.hpp>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace herd::dflash2 {
namespace {
void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(std::string("DFlash2 target token IO: ") + hipGetErrorString(e));
}
struct Buffer {
    float* ptr = nullptr;
    explicit Buffer(size_t n) { check(hipMalloc(&ptr, n * sizeof(float))); }
    ~Buffer() { if (ptr) (void)hipFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};
}
TargetTokenIO::TargetTokenIO(strata::poly::Engine& e) : engine_(e) {
    if (e.next_ || e.n_embd_ != 2048 || e.n_vocab_ != 248320 || !e.tok_embd_ || !e.output_.p)
        throw std::invalid_argument("DFlash2 target token IO: requires a loaded single-device Qwen3.6 target");
    // The scratch buffers below are allocated on whatever device is current, but
    // the engine's stream and weight pointers belong to e.device_. On a different
    // device every pointer handed to engine_.lin() would be foreign.
    int current = -1;
    check(hipGetDevice(&current));
    if (current != e.device_)
        throw std::logic_error("DFlash2 target token IO: current HIP device differs from the engine's");
    // embeddings() reads the table one row at a time with Engine::embed(), which
    // neither scales the row nor replicates it across streams. The engine's own
    // forward uses embed_rows(), which does both: rows are `streams() * n_embd`
    // apart and are multiplied by embed_scale(). A target with two streams or a
    // scaled table would therefore hand the drafter rows the model never saw,
    // and every draft would be wrong for a reason no test would attribute to
    // here. Refuse at construction instead of assuming the unscaled case.
    if (e.streams() != 1)
        throw std::invalid_argument("DFlash2 target token IO: requires a single-stream target");
    if (e.embed_scale() != 1.0f)
        throw std::invalid_argument("DFlash2 target token IO: target scales its embeddings");
}
void TargetTokenIO::embeddings(const int32_t* ids, int rows, float* out) const {
    if (!ids || !out || rows < 1 || rows > 8)
        throw std::invalid_argument("DFlash2 target token IO: invalid embedding arguments");
    // This DFlash2 checkpoint uses the unscaled target embedding table.
    for (int i = 0; i < rows; ++i) {
        if (ids[i] < 0 || ids[i] >= engine_.n_vocab_)
            throw std::out_of_range("DFlash2 target token IO: token outside vocabulary");
        engine_.embed(ids[i], out + size_t(i) * engine_.n_embd_);
    }
}
std::vector<float> TargetTokenIO::logits(const float* hidden, int rows) const {
    if (!hidden || rows < 1 || rows > 7)
        throw std::invalid_argument("DFlash2 target token IO: invalid output arguments");
    auto stream = static_cast<hipStream_t>(engine_.st_);
    // hipMalloc cannot be issued inside a stream capture, and this call site owns
    // its own scratch. Refuse up front with a named error instead of letting the
    // allocation fail inside a graph that the caller believes is being captured.
    hipStreamCaptureStatus capturing = hipStreamCaptureStatusNone;
    check(hipStreamIsCapturing(stream, &capturing));
    if (capturing != hipStreamCaptureStatusNone)
        throw std::logic_error("DFlash2 target token IO: engine stream is capturing a graph");
    const size_t hn = size_t(rows) * engine_.n_embd_;
    const size_t ln = size_t(rows) * engine_.n_vocab_;
    Buffer x(hn), logits(ln);
    check(hipMemcpyAsync(x.ptr, hidden, hn * sizeof(float), hipMemcpyHostToDevice, stream));
    engine_.lin(engine_.output_, x.ptr, logits.ptr, rows);
    // DFlash2's output multiplier defaults to one and it has no softcap.
    std::vector<float> host(ln);
    check(hipMemcpyAsync(host.data(), logits.ptr, ln * sizeof(float), hipMemcpyDeviceToHost, stream));
    check(hipStreamSynchronize(stream));
    for (float value : host)
        if (!std::isfinite(value)) throw std::runtime_error("DFlash2 target token IO: nonfinite logits");
    return host;
}
}
