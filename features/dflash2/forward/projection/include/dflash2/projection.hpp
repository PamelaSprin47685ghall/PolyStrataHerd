#pragma once

#include <dflash2/loader.hpp>

#include <cstddef>

namespace herd::dflash2 {

// A device copy of one 2-D Q4_K or Q6_K GGUF matrix with a projection for up
// to eight contiguous float activation columns. The stream argument is a HIP
// stream; construction and apply only enqueue on it. This owns its buffers.
class Projection {
public:
    // Throws std::invalid_argument for an unsupported type or shape, and
    // std::runtime_error if a device allocation fails.
    Projection(const TensorView& weights, void* stream);
    ~Projection();
    Projection(const Projection&) = delete;
    Projection& operator=(const Projection&) = delete;
    Projection(Projection&&) noexcept;
    Projection& operator=(Projection&&) noexcept;

    // x is ncols rows of n_in floats, y is ncols rows of n_out floats.
    // Not thread-safe: the activation scratch is reused, so calls must not
    // overlap. They must also use one HIP stream (the stream passed to the
    // constructor, or the first apply when that was null); another stream is
    // refused rather than racing the scratch. Buffers stay live until the
    // stream's work has completed.
    void apply(const float* x, float* y, int ncols, void* stream) const;

    int type() const noexcept { return type_; }
    int n_in() const noexcept { return n_in_; }
    int n_out() const noexcept { return n_out_; }

private:
    void release() noexcept;
    void* weights_ = nullptr;
    void* scratch_ = nullptr;
    mutable void* stream_ = nullptr;
    int type_ = 0;
    int n_in_ = 0;
    int n_out_ = 0;
};

} // namespace herd::dflash2
