// Real-checkpoint DFlash2 forward smoke test.
//
// This is not a generation or accuracy test. It assembles ModelWeights from a
// real DFlash2 GGUF, projects through the real Q4_K/Q6_K matrices, and requires
// the GPU forward to agree with the CPU reference, to stay finite, and to be
// bit-identical across identical calls. The input is not a Sage hidden state and
// no candidate token is produced or verified.
//
// Exercise both small and full blocks with prefixes on either side of the
// projection tile size. Each shape must agree within the tolerance below.
// Override the matrix for triage with
//   DFLASH2_SMOKE_SHAPE="context_rows,block_rows"
// which replaces it with that one shape.
#include <dflash2/forward_gpu.hpp>
#include <dflash2/context_gpu.hpp>
#include <dflash2/attention.hpp>
#include <dflash2/gguf_provider.hpp>
#include <dflash2/gguf_weights.hpp>
#include <dflash2/loader.hpp>
#include <dflash2/model.hpp>

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

namespace {

[[noreturn]] void fail(const char* what) {
    std::fprintf(stderr, "gguf_forward_smoke: %s\n", what);
    std::exit(1);
}

void require(const bool condition, const char* what) {
    if (!condition) fail(what);
}

// Deterministic small finite activations: no RNG, no model-specific values.
std::vector<float> activations(const size_t size, const float salt) {
    std::vector<float> x(size);
    for (size_t i = 0; i < size; ++i) {
        // Bounded in [-0.5, 0.5): a reproducible float pattern, not a mock of a
        // distribution the checkpoint expects.
        const int period = 1024;
        const float phase = static_cast<float>(static_cast<int>(i % period)) / float(period);
        x[i] = salt + phase - 0.5f;
    }
    return x;
}

struct Shape {
    int context_rows;
    int block_rows;
};

// A triage threshold, not a derived bound. On the Q4_K_M checkpoint every
// checked shape currently reports exactly zero difference (see
// FORWARD-SEMANTICS.md section 8), so this constant never decides the verdict
// today; it is kept only so a future regression fails instead of printing. It
// does not bound the error a Q8_1 activation code crossing one block scale can
// still produce on a different input.
constexpr float kTolerance = 0.01f;

// Positions are absolute and strictly increasing, and the block starts after
// the whole prefix.
std::vector<int64_t> prefix_positions(const int rows) {
    std::vector<int64_t> out;
    out.reserve(static_cast<size_t>(rows));
    for (int i = 0; i < rows; ++i) out.push_back(int64_t(100 + i));
    return out;
}

// One shape: CPU reference, GPU forward, and repeats of both. Returns
// the largest absolute difference and reports every violated condition. It does
// not throw, so one bad shape does not hide the others.
float check_shape(const herd::dflash2::ModelWeights& weights,
                  const herd::dflash2::GgufMatrixProvider& matrices,
                  const Shape shape, bool& ok) {
    if (shape.block_rows < 1 || shape.block_rows > 8 || shape.context_rows < 0) {
        std::fprintf(stderr, "gguf_forward_smoke: shape %d,%d is out of range\n",
                     shape.context_rows, shape.block_rows);
        ok = false;
        return INFINITY;
    }
    const auto features =
        activations(size_t(shape.context_rows) * weights.taps * weights.hidden, 0.125f);
    const auto embedding = activations(size_t(shape.block_rows) * weights.hidden, -0.125f);
    const auto context_positions = prefix_positions(shape.context_rows);
    std::vector<int64_t> block_positions;
    for (int i = 0; i < shape.block_rows; ++i)
        block_positions.push_back(int64_t(100 + shape.context_rows + i));

    const auto first = herd::dflash2::forward(
        weights, matrices, features.data(), shape.context_rows, context_positions.data(),
        embedding.data(), shape.block_rows, block_positions.data());
    if (first.size() != size_t(shape.block_rows) * weights.hidden) {
        std::fprintf(stderr, "gguf_forward_smoke: shape %d,%d reference output size wrong\n",
                     shape.context_rows, shape.block_rows);
        ok = false;
        return INFINITY;
    }
    for (const float v : first)
        if (!std::isfinite(v)) {
            std::fprintf(stderr, "gguf_forward_smoke: shape %d,%d reference is non-finite\n",
                         shape.context_rows, shape.block_rows);
            ok = false;
            return INFINITY;
        }

    const auto device_forward = herd::dflash2::forward_gpu(
        weights, matrices, features.data(), shape.context_rows, context_positions.data(),
        embedding.data(), shape.block_rows, block_positions.data());
    if (device_forward.size() != first.size()) {
        std::fprintf(stderr, "gguf_forward_smoke: shape %d,%d GPU output size wrong\n",
                     shape.context_rows, shape.block_rows);
        ok = false;
        return INFINITY;
    }
    float max_diff = 0.0f;
    for (size_t i = 0; i < first.size(); ++i) {
        if (!std::isfinite(device_forward[i])) {
            std::fprintf(stderr, "gguf_forward_smoke: shape %d,%d GPU forward non-finite\n",
                         shape.context_rows, shape.block_rows);
            ok = false;
            return INFINITY;
        }
        max_diff = std::max(max_diff, std::fabs(first[i] - device_forward[i]));
    }

    const auto second = herd::dflash2::forward(
        weights, matrices, features.data(), shape.context_rows, context_positions.data(),
        embedding.data(), shape.block_rows, block_positions.data());
    if (second.size() != first.size() ||
        std::memcmp(first.data(), second.data(), first.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "gguf_forward_smoke: shape %d,%d reference is not bit-identical\n",
                     shape.context_rows, shape.block_rows);
        ok = false;
    }
    uint64_t hash = 14695981039346656037ULL;
    const auto* bytes = reinterpret_cast<const unsigned char*>(device_forward.data());
    for (size_t i = 0; i < device_forward.size() * sizeof(float); ++i) {
        hash ^= bytes[i];
        hash *= 1099511628211ULL;
    }
    std::printf("gpu_bytes_fnv1a64=%016llx\n", static_cast<unsigned long long>(hash));
    const auto device_second = herd::dflash2::forward_gpu(
        weights, matrices, features.data(), shape.context_rows, context_positions.data(),
        embedding.data(), shape.block_rows, block_positions.data());
    if (device_second.size() != device_forward.size() ||
        std::memcmp(device_forward.data(), device_second.data(), device_forward.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "gguf_forward_smoke: shape %d,%d GPU forward is not bit-identical\n",
                     shape.context_rows, shape.block_rows);
        ok = false;
    }
    if (!(max_diff < kTolerance)) {
        std::fprintf(stderr,
                     "gguf_forward_smoke: shape %d,%d GPU forward differs from the CPU reference "
                     "by %.9g (tolerance %g)\n",
                     shape.context_rows, shape.block_rows, double(max_diff), double(kTolerance));
        ok = false;
    }
    return max_diff;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) fail("usage: gguf_forward_smoke CHECKPOINT.gguf");
        herd::dflash2::Loader loader(argv[1]);
        herd::dflash2::GgufMatrixProvider matrices(loader);
        herd::dflash2::ModelWeights weights = herd::dflash2::assemble_model_weights(loader);

        // Device-resident path must match the existing host-staging path,
        // including more than eight rows (multiple queued projections).
        {
            constexpr int rows = 9;
            const int input = weights.taps * weights.hidden;
            const int output = weights.hidden;
            const auto x = activations(size_t(rows) * input, 0.0f);
            std::vector<float> host(size_t(rows) * output), device(host.size());
            matrices.project(herd::dflash2::Matrix::Context, -1, x.data(), host.data(), rows, input, output);
            float *dx = nullptr, *dy = nullptr;
            require(hipMalloc(&dx, x.size() * sizeof(float)) == hipSuccess, "device input allocation");
            require(hipMalloc(&dy, device.size() * sizeof(float)) == hipSuccess, "device output allocation");
            auto stream = reinterpret_cast<hipStream_t>(matrices.stream());
            require(hipMemcpyAsync(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice, stream) == hipSuccess, "device input copy");
            matrices.project_device(herd::dflash2::Matrix::Context, -1, dx, dy, rows, input, output);
            require(hipMemcpyAsync(device.data(), dy, device.size() * sizeof(float), hipMemcpyDeviceToHost, stream) == hipSuccess, "device output copy");
            require(hipStreamSynchronize(stream) == hipSuccess, "device projection synchronization");
            require(std::memcmp(host.data(), device.data(), host.size() * sizeof(float)) == 0, "device projection differs from host path");
            float* dw = nullptr;
            require(hipMalloc(&dw, weights.context_norm.size() * sizeof(float)) == hipSuccess, "norm allocation");
            require(hipMemcpyAsync(dw, weights.context_norm.data(), weights.context_norm.size() * sizeof(float), hipMemcpyHostToDevice, stream) == hipSuccess, "norm copy");
            herd::dflash2::rms_norm_heads(host.data(), rows, 1, output, weights.context_norm.data(), weights.epsilon);
            herd::dflash2::prepare_context_gpu(matrices, dx, dw, dy, rows, output, weights.taps, weights.epsilon);
            require(hipMemcpyAsync(device.data(), dy, device.size() * sizeof(float), hipMemcpyDeviceToHost, stream) == hipSuccess, "context output copy");
            require(hipStreamSynchronize(stream) == hipSuccess, "context synchronization");
            for (size_t i = 0; i < host.size(); ++i)
                require(std::fabs(host[i] - device[i]) <= 1e-4f * (1.0f + std::fabs(host[i])), "context GPU differs from CPU reference");
            require(hipFree(dw) == hipSuccess, "norm free");
            require(hipFree(dx) == hipSuccess, "device input free");
            require(hipFree(dy) == hipSuccess, "device output free");
        }

        require(weights.layers.size() == 6, "checkpoint does not have six drafter layers");

        // Production block shape is a full eight-row candidate block over a
        // prefix longer than the projection tiling; the two conditions interact,
        // so both are always covered.
        std::vector<Shape> shapes = {{1, 2}, {1, 8}, {16, 2}, {16, 8}};
        if (const char* s = std::getenv("DFLASH2_SMOKE_SHAPE")) {
            Shape single{0, 0};
            if (std::sscanf(s, "%d,%d", &single.context_rows, &single.block_rows) != 2)
                fail("DFLASH2_SMOKE_SHAPE must be \"context_rows,block_rows\"");
            shapes.assign(1, single);
        }

        bool ok = true;
        for (const Shape shape : shapes) {
            const float max_diff = check_shape(weights, matrices, shape, ok);
            std::printf("shape %2d,%d  contexts=%d block=%d  max_abs_diff=%.9g\n",
                        shape.context_rows, shape.block_rows, shape.context_rows,
                        shape.block_rows, double(max_diff));
        }

        hipError_t error = hipGetLastError();
        require(error == hipSuccess, hipGetErrorString(error));
        if (!ok) {
            std::fprintf(stderr, "gguf_forward_smoke: FAIL %zu shape(s) checked\n", shapes.size());
            return 1;
        }
        std::printf("gguf_forward_smoke: PASS shapes=%zu hidden=%d finite=yes repeat=bitwise\n",
                    shapes.size(), weights.hidden);
        std::printf("gguf_forward_smoke: synthetic activation, no candidate token, no accuracy claim\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "gguf_forward_smoke: %s\n", e.what());
        return 1;
    }
}
