#include <dflash2/projection.hpp>

#include <strata/kernels/native_mmvq.hpp>

#include <hip/hip_runtime.h>

#include <stdexcept>
#include <string>

namespace herd::dflash2 {
namespace {

void check(const hipError_t error, const char* what) {
    if (error != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(error));
}

} // namespace

Projection::Projection(const TensorView& weights, void* stream) : type_(int(weights.type)), stream_(stream) {
    if (type_ != 12 && type_ != 14)
        throw std::invalid_argument("DFlash2 projection needs Q4_K (12) or Q6_K (14)");
    if (weights.shape.size() != 2 || !weights.data)
        throw std::invalid_argument("DFlash2 projection needs a two-dimensional tensor");
    if (weights.shape[0] > uint64_t(INT32_MAX) || weights.shape[1] > uint64_t(INT32_MAX))
        throw std::invalid_argument("DFlash2 projection shape is too large");
    n_in_ = int(weights.shape[0]);
    n_out_ = int(weights.shape[1]);
    if (n_in_ <= 0 || n_out_ <= 0 || n_in_ % 256 != 0)
        throw std::invalid_argument("DFlash2 projection needs n_in a positive multiple of 256 and positive n_out");
    if (weights.bytes != strata::kernels::native_mmvq_weight_bytes(type_, n_in_, n_out_))
        throw std::invalid_argument("DFlash2 projection weight byte count disagrees with its type and shape");
    if (!strata::kernels::native_mmvq_supported(type_))
        throw std::invalid_argument("DFlash2 projection type is not supported by this build");

    try {
        check(hipMalloc(&weights_, weights.bytes), "DFlash2 projection weight allocation");
        check(hipMalloc(&scratch_, strata::kernels::native_q8_1_bytes(n_in_, 8)),
              "DFlash2 projection activation allocation");
        // Synchronous so a later apply() on any stream sees the complete copy.
        check(hipMemcpy(weights_, weights.data, weights.bytes, hipMemcpyHostToDevice),
              "DFlash2 projection weight upload");
    } catch (...) {
        release();
        throw;
    }
}

Projection::~Projection() { release(); }

void Projection::release() noexcept {
    if (scratch_) (void) hipFree(scratch_);
    if (weights_) (void) hipFree(weights_);
    scratch_ = nullptr;
    weights_ = nullptr;
}

Projection::Projection(Projection&& other) noexcept
    : weights_(other.weights_), scratch_(other.scratch_), stream_(other.stream_), type_(other.type_), n_in_(other.n_in_), n_out_(other.n_out_) {
    other.weights_ = nullptr;
    other.scratch_ = nullptr;
    other.stream_ = nullptr;
}

Projection& Projection::operator=(Projection&& other) noexcept {
    if (this != &other) {
        release();
        weights_ = other.weights_;
        scratch_ = other.scratch_;
        stream_ = other.stream_;
        type_ = other.type_;
        n_in_ = other.n_in_;
        n_out_ = other.n_out_;
        other.weights_ = nullptr;
        other.scratch_ = nullptr;
        other.stream_ = nullptr;
    }
    return *this;
}

void Projection::apply(const float* x, float* y, int ncols, void* stream) const {
    if (!weights_ || !x || !y || ncols < 1 || ncols > 8)
        throw std::invalid_argument("DFlash2 projection apply needs a live projection, pointers, and 1..8 columns");
    if (!stream_) stream_ = stream;
    if (!stream || stream != stream_)
        throw std::invalid_argument("DFlash2 projection apply must reuse one non-null stream; scratch is not concurrent");
    strata::kernels::native_quantize_q8_1(x, scratch_, n_in_, ncols, stream);
    strata::kernels::native_mmvq(type_, weights_, scratch_, y, n_in_, n_out_, ncols, stream);
    check(hipGetLastError(), "DFlash2 projection launch");
}

} // namespace herd::dflash2
