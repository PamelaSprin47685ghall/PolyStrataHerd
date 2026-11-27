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
// logits() rejects more than this many rows; the scratch below is sized once
// for the largest accepted proposal.
constexpr int kMaxLogitRows = 7;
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
    check(hipMalloc(&device_hidden_, size_t(kMaxLogitRows) * size_t(e.n_embd_) * sizeof(float)));
    try {
        check(hipMalloc(&device_logits_, size_t(kMaxLogitRows) * size_t(e.n_vocab_) * sizeof(float)));
    } catch (...) {
        (void)hipFree(device_hidden_);
        device_hidden_ = nullptr;
        throw;
    }
}
TargetTokenIO::~TargetTokenIO() {
    if (device_logits_) (void)hipFree(device_logits_);
    if (device_hidden_) (void)hipFree(device_hidden_);
    device_logits_ = nullptr;
    device_hidden_ = nullptr;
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
    // The scratch is allocated once in the constructor, but the device-to-host
    // copy below still cannot become a graph node. Refuse up front with a named
    // error instead of failing inside a capture the caller believes is running.
    hipStreamCaptureStatus capturing = hipStreamCaptureStatusNone;
    check(hipStreamIsCapturing(stream, &capturing));
    if (capturing != hipStreamCaptureStatusNone)
        throw std::logic_error("DFlash2 target token IO: engine stream is capturing a graph");
    const size_t hn = size_t(rows) * engine_.n_embd_;
    const size_t ln = size_t(rows) * engine_.n_vocab_;
    check(hipMemcpyAsync(device_hidden_, hidden, hn * sizeof(float), hipMemcpyHostToDevice, stream));
    engine_.lin(engine_.output_, device_hidden_, device_logits_, rows);
    // DFlash2's output multiplier defaults to one and it has no softcap.
    std::vector<float> host(ln);
    check(hipMemcpyAsync(host.data(), device_logits_, ln * sizeof(float), hipMemcpyDeviceToHost, stream));
    check(hipStreamSynchronize(stream));
    for (float value : host)
        if (!std::isfinite(value)) throw std::runtime_error("DFlash2 target token IO: nonfinite logits");
    return host;
}
// The batched selector consumes the device logits directly, so this entry
// stops before the host copy: a seven-row proposal would otherwise move
// 6.95 MB over PCIe and scan it for finiteness on one thread per round.
void TargetTokenIO::logits_device(const float* hidden, int rows, const float** device_logits,
    const float** device_hidden, void** stream) const {
    if (!hidden || !device_logits || !device_hidden || !stream || rows < 1 || rows > 7)
        throw std::invalid_argument("DFlash2 target token IO: invalid output arguments");
    auto s = static_cast<hipStream_t>(engine_.st_);
    hipStreamCaptureStatus capturing = hipStreamCaptureStatusNone;
    check(hipStreamIsCapturing(s, &capturing));
    if (capturing != hipStreamCaptureStatusNone)
        throw std::logic_error("DFlash2 target token IO: engine stream is capturing a graph");
    const size_t hn = size_t(rows) * engine_.n_embd_;
    check(hipMemcpyAsync(device_hidden_, hidden, hn * sizeof(float), hipMemcpyHostToDevice, s));
    engine_.lin(engine_.output_, device_hidden_, device_logits_, rows);
    *device_logits = device_logits_;
    *device_hidden = device_hidden_;
    *stream = engine_.st_;
}
}
