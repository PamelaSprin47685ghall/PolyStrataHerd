#include <dflash2/gguf_provider.hpp>
#include <dflash2/loader.hpp>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace herd::dflash2 {
namespace {

void check(const hipError_t error, const char* what) {
    if (error != hipSuccess)
        throw std::runtime_error(std::string("DFlash2 GGUF provider: ") + what + ": " + hipGetErrorString(error));
}

const char* suffix(const Matrix matrix) {
    switch (matrix) {
    case Matrix::AttnConv: return "attn_conv_proj.weight";
    case Matrix::Query:    return "attn_q.weight";
    case Matrix::Key:      return "attn_k.weight";
    case Matrix::Value:    return "attn_v.weight";
    case Matrix::Output:   return "attn_output.weight";
    case Matrix::FfnConv:  return "ffn_conv_proj.weight";
    case Matrix::Gate:     return "ffn_gate.weight";
    case Matrix::Up:       return "ffn_up.weight";
    case Matrix::Down:     return "ffn_down.weight";
    case Matrix::Context:  break;
    }
    throw std::invalid_argument("DFlash2 GGUF provider: Context has no layer suffix");
}

size_t slot(const Matrix matrix, const int layer) {
    if (matrix == Matrix::Context) {
        if (layer != -1)
            throw std::invalid_argument("DFlash2 GGUF provider: Context needs layer -1");
        return 0;
    }
    if (layer < 0 || layer >= 6)
        throw std::invalid_argument("DFlash2 GGUF provider: layer must be 0..5");
    size_t offset = 0;
    switch (matrix) {
    case Matrix::AttnConv: offset = 0; break;
    case Matrix::Query:    offset = 1; break;
    case Matrix::Key:      offset = 2; break;
    case Matrix::Value:    offset = 3; break;
    case Matrix::Output:   offset = 4; break;
    case Matrix::FfnConv:  offset = 5; break;
    case Matrix::Gate:     offset = 6; break;
    case Matrix::Up:       offset = 7; break;
    case Matrix::Down:     offset = 8; break;
    default: throw std::invalid_argument("DFlash2 GGUF provider: invalid matrix identifier");
    }
    return 1 + size_t(layer) * 9 + offset;
}

} // namespace

GgufMatrixProvider::GgufMatrixProvider(const Loader& checkpoint) {
    // Every checkpoint matrix is uploaded once. Input widths are the GGUF's
    // dimension zero; the provider checks each caller against them.
    auto add = [&](Matrix matrix, int layer, const std::string& name) {
        const TensorView& t = checkpoint.tensor(name);
        if (t.type != 12 && t.type != 14)
            throw std::invalid_argument("DFlash2 GGUF provider: " + name + " is not Q4_K or Q6_K");
        if (t.shape.size() != 2 || t.shape[0] == 0 || t.shape[1] == 0 ||
            t.shape[0] > uint64_t(INT32_MAX) || t.shape[1] > uint64_t(INT32_MAX))
            throw std::invalid_argument("DFlash2 GGUF provider: invalid matrix shape for " + name);
        const size_t at = slot(matrix, layer);
        if (at >= entries_.size() || owned_[at])
            throw std::logic_error("DFlash2 GGUF provider: duplicate matrix slot");
        owned_[at] = std::make_unique<Projection>(t, stream_);
        entries_[at] = Entry{owned_[at].get(), int(t.shape[0]), int(t.shape[1])};
    };

    try {
        check(hipStreamCreateWithFlags(reinterpret_cast<hipStream_t*>(&stream_), hipStreamNonBlocking),
              "stream creation");
        constexpr int kMaxRows = 8, kMaxInput = 16384, kMaxOutput = 6144;
        check(hipMalloc(reinterpret_cast<void**>(&device_x_), size_t(kMaxRows) * kMaxInput * sizeof(float)),
              "activation staging allocation");
        check(hipMalloc(reinterpret_cast<void**>(&device_y_), size_t(kMaxRows) * kMaxOutput * sizeof(float)),
              "result staging allocation");
        max_rows_ = kMaxRows;
        add(Matrix::Context, -1, "fc.weight");
        for (int layer = 0; layer < 6; ++layer)
            for (Matrix matrix : {Matrix::AttnConv, Matrix::Query, Matrix::Key, Matrix::Value,
                                  Matrix::Output, Matrix::FfnConv, Matrix::Gate, Matrix::Up,
                                  Matrix::Down}) {
                const std::string name =
                    "blk." + std::to_string(layer) + "." + suffix(matrix);
                add(matrix, layer, name);
            }
    } catch (...) {
        for (auto& projection : owned_) projection.reset();
        if (device_x_) (void) hipFree(device_x_);
        if (device_y_) (void) hipFree(device_y_);
        if (stream_) (void) hipStreamDestroy(reinterpret_cast<hipStream_t>(stream_));
        stream_ = nullptr;
        device_x_ = device_y_ = nullptr;
        throw;
    }
}

GgufMatrixProvider::~GgufMatrixProvider() {
    // The projections own device buffers. The stream must be idle before they
    // are released; every project() synchronizes, so no work remains here.
    if (stream_) (void) hipStreamSynchronize(reinterpret_cast<hipStream_t>(stream_));
    for (auto& projection : owned_) projection.reset();
    for (void* buffer : workspace_) if (buffer) (void) hipFree(buffer);
    if (device_x_) (void) hipFree(device_x_);
    if (device_y_) (void) hipFree(device_y_);
    if (stream_) (void) hipStreamDestroy(reinterpret_cast<hipStream_t>(stream_));
}

void* GgufMatrixProvider::forward_workspace(const size_t slot, const size_t bytes) const {
    if (slot >= workspace_.size())
        throw std::invalid_argument("DFlash2 GGUF provider: invalid workspace slot");
    if (bytes <= workspace_bytes_[slot]) return workspace_[slot];
    // A failed previous forward can leave queued work referencing the old slot.
    check(hipStreamSynchronize(reinterpret_cast<hipStream_t>(stream_)), "workspace synchronization");
    size_t capacity = workspace_bytes_[slot];
    if (capacity == 0) capacity = 256;
    while (capacity < bytes && capacity <= std::numeric_limits<size_t>::max() / 2)
        capacity *= 2;
    if (capacity < bytes) capacity = bytes;
    void* next = nullptr;
    check(hipMalloc(&next, capacity), "forward workspace allocation");
    if (workspace_[slot]) (void) hipFree(workspace_[slot]);
    workspace_[slot] = next;
    workspace_bytes_[slot] = capacity;
    return next;
}

const GgufMatrixProvider::Entry& GgufMatrixProvider::entry(const Matrix matrix, const int layer) const {
    const size_t at = slot(matrix, layer);
    if (at >= entries_.size() || !entries_[at].projection)
        throw std::logic_error("DFlash2 GGUF provider: matrix not loaded");
    return entries_[at];
}

void GgufMatrixProvider::project_device(const Matrix matrix, const int layer, const float* x, float* y,
                                        const int rows, const int input_width, const int output_width) const {
    const Entry& e = entry(matrix, layer);
    if (!x || !y || rows < 1 || input_width != e.input || output_width != e.output)
        throw std::invalid_argument("DFlash2 GGUF provider: invalid device projection arguments");
    for (int first = 0; first < rows;) {
        const int n = std::min(max_rows_, rows - first);
        e.projection->apply(x + size_t(first) * input_width, y + size_t(first) * output_width, n, stream_);
        first += n;
    }
}

void GgufMatrixProvider::project(const Matrix matrix, const int layer, const float* x, float* y,
                                 const int rows, const int input_width, const int output_width) const {
    const Entry& e = entry(matrix, layer);
    if (!x || !y || rows < 1)
        throw std::invalid_argument("DFlash2 GGUF provider: invalid pointers or rows");
    if (input_width != e.input || output_width != e.output)
        throw std::invalid_argument("DFlash2 GGUF provider: requested width differs from checkpoint");
    const hipStream_t stream = reinterpret_cast<hipStream_t>(stream_);
    for (int first = 0; first < rows;) {
        const int n = std::min(max_rows_, rows - first);
        check(hipMemcpyAsync(device_x_, x + size_t(first) * input_width,
                             size_t(n) * size_t(input_width) * sizeof(float),
                             hipMemcpyHostToDevice, stream), "activation upload");
        e.projection->apply(device_x_, device_y_, n, stream_);
        check(hipMemcpyAsync(y + size_t(first) * output_width, device_y_,
                             size_t(n) * size_t(output_width) * sizeof(float),
                             hipMemcpyDeviceToHost, stream), "result download");
        check(hipStreamSynchronize(stream), "projection synchronization");
        first += n;
    }
}

} // namespace herd::dflash2
