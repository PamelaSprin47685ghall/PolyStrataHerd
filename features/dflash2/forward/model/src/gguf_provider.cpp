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
    // Constants were uploaded with a synchronous copy, so the stream is already
    // idle for them; they are freed after the projections only because the
    // projections share the stream the destructor synchronized above.
    for (const Constant& constant : constants_) if (constant.device) (void) hipFree(constant.device);
    // The prefix cache holds only device buffers; the stream was synchronized
    // above, so nothing can read them once they are freed here.
    release_prefix_storage();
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

const float* GgufMatrixProvider::constant(const float* host, const size_t bytes) const {
    if (!host || bytes == 0 || bytes % sizeof(float) != 0)
        throw std::invalid_argument("DFlash2 GGUF provider: invalid constant buffer");
    // Identity is the host pointer plus its size: the model's weight vectors do
    // not move, so a repeated round finds its entry without comparing contents.
    for (const Constant& constant : constants_)
        if (constant.host == host && constant.bytes == bytes) return constant.device;
    float* device = nullptr;
    check(hipMalloc(reinterpret_cast<void**>(&device), bytes), "constant allocation");
    try {
        // Synchronous, not stream-ordered: the caller hands this pointer to a
        // projection on the provider stream immediately, and to the forward
        // stream whose ordering this class does not own. A blocking copy is the
        // only one every stream is guaranteed to see completed.
        check(hipMemcpy(device, host, bytes, hipMemcpyHostToDevice), "constant upload");
    } catch (...) {
        (void) hipFree(device);
        throw;
    }
    constants_.push_back(Constant{host, bytes, device});
    return device;
}

void GgufMatrixProvider::release_prefix_storage() const noexcept {
    for (int buffer = 0; buffer < 2; ++buffer)
        for (int layer = 0; layer < 6; ++layer) {
            if (prefix_.keys[buffer][layer]) (void) hipFree(prefix_.keys[buffer][layer]);
            if (prefix_.vals[buffer][layer]) (void) hipFree(prefix_.vals[buffer][layer]);
            prefix_.keys[buffer][layer] = nullptr;
            prefix_.vals[buffer][layer] = nullptr;
        }
    prefix_.capacity = 0;
    prefix_.which = 0;
    prefix_.count = 0;
    prefix_.base = 0;
    prefix_.revision = 0;
    prefix_.kv = 0;
}

void GgufMatrixProvider::ensure_prefix_storage(const int needed_rows, const int kv_width) const {
    if (needed_rows <= 0 || kv_width <= 0) return;
    if (prefix_.capacity >= needed_rows && prefix_.kv == kv_width) return;
    // Rows queued on this stream may still address the old buffers.
    check(hipStreamSynchronize(reinterpret_cast<hipStream_t>(stream_)), "prefix storage synchronization");
    release_prefix_storage();
    // Two thousand three hundred and four rows: the drafter's sliding window is
    // sliding_window - 1 = 2047, and attention reads the prefix plus one block
    // of at most eight rows as one contiguous span, so 2047 + 8 must fit without
    // doubling. A longer prefix doubles instead.
    size_t capacity = 2304;
    while (capacity < size_t(needed_rows)) capacity *= 2;
    for (int buffer = 0; buffer < 2; ++buffer)
        for (int layer = 0; layer < 6; ++layer) {
            check(hipMalloc(reinterpret_cast<void**>(&prefix_.keys[buffer][layer]),
                            capacity * size_t(kv_width) * sizeof(float)), "prefix key allocation");
            try {
                check(hipMalloc(reinterpret_cast<void**>(&prefix_.vals[buffer][layer]),
                                capacity * size_t(kv_width) * sizeof(float)), "prefix value allocation");
            } catch (...) {
                // Leave the cache empty rather than half allocated: a later plan
                // must not read a null Value buffer as if it held rows.
                (void) hipFree(prefix_.keys[buffer][layer]);
                prefix_.keys[buffer][layer] = nullptr;
                release_prefix_storage();
                throw;
            }
        }
    prefix_.capacity = int(capacity);
    prefix_.kv = kv_width;
    prefix_.which = 0;
    prefix_.count = 0;
    prefix_.base = 0;
    prefix_.revision = 0;
}

GgufMatrixProvider::PrefixPlan GgufMatrixProvider::prefix_plan(
    const int64_t* positions, const int rows, const uint64_t revision,
    const int hidden, const int kv_width) const {
    (void) hidden;   // the context projection is not cached; only its rows feed Key/Value
    PrefixPlan plan;
    plan.source = prefix_.which;
    plan.target = 1 - prefix_.which;
    plan.compute = rows > 0 ? rows : 0;
    // The block's own rows are projected into these same buffers even when no
    // prefix row is reusable, so the storage exists unconditionally. Attention
    // reads the prefix and the block as one contiguous span, hence the eight
    // spare rows.
    if (kv_width > 0)
        ensure_prefix_storage((rows > 0 ? rows : 0) + 8, kv_width);
    // Nothing to reuse: no positions, no generation, no storage, or a row width
    // the cache was not built for. Not an error - a full recompute produces the
    // same numbers the uncached path produced on every round.
    if (!positions || rows <= 0 || revision == 0 || prefix_.capacity <= 0 || prefix_.kv != kv_width) {
        prefix_.count = 0;
        prefix_.revision = 0;
        return plan;
    }
    // The cache is indexed by absolute position, so the request must be one
    // contiguous increasing run: over a gap, two different rows would share a
    // position and the second would silently overwrite the first.
    for (int i = 1; i < rows; ++i)
        if (positions[i] != positions[i - 1] + 1) {
            prefix_.count = 0;
            prefix_.revision = 0;
            return plan;
        }
    if (rows + 8 > prefix_.capacity) return plan;
    if (prefix_.count == 0 || prefix_.revision != revision) return plan;
    const int64_t first = positions[0];
    // The request must overlap the stored run or start where it ends. A start
    // before the stored base is a prefix this cache cannot reach; a start after
    // the stored end leaves a gap.
    if (first < prefix_.base || first > prefix_.base + prefix_.count) {
        prefix_.count = 0;
        prefix_.revision = 0;
        return plan;
    }
    const int shift = int(first - prefix_.base);
    // The same head means the new rows land after the live rows in the buffer that
    // already holds them: nothing moves, so nothing is copied. The blocking rows
    // past the prefix are rewritten every round anyway, so they are not data. This
    // is the steady state of a prefix that has not reached the sliding window,
    // which is the case the drafter must win to pay for itself.
    if (shift == 0) {
        int same = prefix_.count;
        if (same > rows) same = rows;
        plan.reuse = same;
        plan.compute = rows - same;
        plan.target = prefix_.which;
        plan.shift = 0;
        plan.move = false;
        plan.reset = false;
        return plan;
    }
    int keep = prefix_.count - shift;
    if (keep > rows) keep = rows;
    plan.reuse = keep;
    plan.compute = rows - keep;
    plan.shift = shift;
    plan.move = keep > 0;
    plan.reset = false;
    return plan;
}

void GgufMatrixProvider::prefix_move(const PrefixPlan& plan) const {
    if (!plan.move || plan.reuse <= 0) return;
    auto stream = reinterpret_cast<hipStream_t>(stream_);
    const size_t row = size_t(prefix_.kv);
    const size_t bytes = size_t(plan.reuse) * row * sizeof(float);
    const size_t offset = size_t(plan.shift) * row;
    for (int layer = 0; layer < 6; ++layer) {
        float* const key_target = prefix_.keys[plan.target][layer];
        const float* const key_source = prefix_.keys[plan.source][layer];
        float* const val_target = prefix_.vals[plan.target][layer];
        const float* const val_source = prefix_.vals[plan.source][layer];
        // Distinct buffers, so the copy cannot overlap: no undefined behaviour
        // and no need for a shift kernel.
        if (!key_target || !key_source || !val_target || !val_source) continue;
        check(hipMemcpyAsync(key_target, key_source + offset, bytes, hipMemcpyDeviceToDevice, stream),
              "prefix key move");
        check(hipMemcpyAsync(val_target, val_source + offset, bytes, hipMemcpyDeviceToDevice, stream),
              "prefix value move");
    }
}

void GgufMatrixProvider::prefix_commit(const PrefixPlan& plan, const int rows,
                                       const int64_t first_position, const uint64_t revision) const {
    // A round with no generation (revision 0) must not publish anything: the
    // consumer said it cannot name the history, and a stored count with revision 0
    // would then match the next round's revision 0 and be reused anyway.
    if (revision == 0) {
        prefix_.count = 0;
        prefix_.revision = 0;
        return;
    }
    if (prefix_.capacity < rows + 8 || prefix_.kv <= 0) return;
    prefix_.which = plan.target;
    prefix_.count = rows;
    prefix_.base = first_position;
    prefix_.revision = revision;
}

float* GgufMatrixProvider::prefix_keys(const int buffer, const int layer) const {
    if (buffer < 0 || buffer > 1 || layer < 0 || layer >= 6)
        throw std::invalid_argument("DFlash2 GGUF provider: invalid prefix buffer");
    if (!prefix_.keys[buffer][layer])
        throw std::logic_error("DFlash2 GGUF provider: prefix cache is not allocated");
    return prefix_.keys[buffer][layer];
}

float* GgufMatrixProvider::prefix_vals(const int buffer, const int layer) const {
    if (buffer < 0 || buffer > 1 || layer < 0 || layer >= 6)
        throw std::invalid_argument("DFlash2 GGUF provider: invalid prefix buffer");
    if (!prefix_.vals[buffer][layer])
        throw std::logic_error("DFlash2 GGUF provider: prefix cache is not allocated");
    return prefix_.vals[buffer][layer];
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
