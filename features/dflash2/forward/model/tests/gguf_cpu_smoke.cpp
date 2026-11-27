// CPU-only real-checkpoint forward smoke test for DFlash2.
// Matrix products use the checkpoint's Q4_K and Q6_K weights, dequantized by
// the upstream CPU reference. This checks execution, not accuracy against an
// independent implementation or the GPU's Q8_1 activation quantization.
#include <strata/artifact/dequant.hpp>
#include <dflash2/gguf_weights.hpp>
#include <dflash2/loader.hpp>
#include <dflash2/model.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(const bool condition, const char* what) {
    if (!condition) throw std::runtime_error(what);
}

// Deterministic bounded activations: no RNG, no model-specific values.
std::vector<float> activations(const size_t size, const float salt) {
    std::vector<float> x(size);
    for (size_t i = 0; i < size; ++i) {
        const int period = 1024;
        const float phase = static_cast<float>(static_cast<int>(i % period)) / float(period);
        x[i] = salt + phase - 0.5f;
    }
    return x;
}

// Round a float to the nearest FP16 value, so a CPU emulation of the device
// path stores its quantization scale with the same precision the device does.
// Without this, a comparison would credit the CPU with resolution the device
// does not have.
float to_half_precision(const float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t sign = bits & 0x80000000u;
    const std::uint32_t exponent = (bits >> 23) & 0xFFu;
    std::uint32_t mantissa = bits & 0x7FFFFFu;
    const auto apply_sign = [sign](const float magnitude) {
        return sign ? -magnitude : magnitude;
    };
    if (exponent == 0xFFu) return value;                 // inf/nan unchanged
    int e = int(exponent) - 127;
    if (e < -14) {                                       // FP16 subnormal or zero
        const std::uint32_t full = mantissa | 0x800000u;
        const int shift = -14 - e + 13;
        if (shift >= 32) return apply_sign(0.0f);
        std::uint32_t q = full >> shift;
        const std::uint32_t rest = full & ((1u << shift) - 1u);
        const std::uint32_t half = 1u << (shift - 1);
        if (rest > half || (rest == half && (q & 1u))) ++q;
        return apply_sign(std::ldexp(float(q), -24));
    }
    if (e > 15) return apply_sign(std::numeric_limits<float>::infinity());
    std::uint32_t q = mantissa >> 13;
    const std::uint32_t rest = mantissa & 0x1FFFu;
    if (rest > 0x1000u || (rest == 0x1000u && (q & 1u))) {
        if (++q == 0x400u) {
            q = 0;
            if (++e > 15) return apply_sign(std::numeric_limits<float>::infinity());
        }
    }
    return apply_sign(std::ldexp(float(0x400u + q), e - 10));
}

// Q8_1-inspired diagnostic: quantize with the float scale and store it in FP16.
// The device's Q8_1 sum and native dot-product arithmetic are not emulated.
struct Q8_1 {
    std::vector<std::int8_t> values;
    std::vector<float> scales;   // one per 32 inputs
    void assign(const float* x, const int n) {
        const int blocks = n / 32;
        values.resize(static_cast<size_t>(n));
        scales.resize(static_cast<size_t>(blocks));
        for (int b = 0; b < blocks; ++b) {
            const float* p = x + static_cast<size_t>(b) * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(p[j]));
            const float d = std::min(amax / 127.0f, 65504.0f);
            scales[static_cast<size_t>(b)] = to_half_precision(d);
            for (int j = 0; j < 32; ++j) {
                const float q = amax == 0.0f ? 0.0f : std::round(p[j] / d);
                const float clamped = std::max(-127.0f, std::min(127.0f, q));
                values[static_cast<size_t>(b) * 32 + j] = std::int8_t(clamped);
            }
        }
    }
};

// Matrix storage is output-major; GGUF dimension zero is contiguous.
struct HostMatrices final : herd::dflash2::MatrixProvider {
    // Optional approximate activation quantization, not a device-parity path.
    // The float reference remains the default.
    explicit HostMatrices(const herd::dflash2::Loader& loader, const bool activations_q8_1 = false)
        : loader_(loader), activations_q8_1_(activations_q8_1) {}

    void project(const herd::dflash2::Matrix matrix, const int layer, const float* x, float* y,
                 const int rows, const int input_width, const int output_width) const override {
        using herd::dflash2::Matrix;
        const char* suffix = nullptr;
        switch (matrix) {
        case Matrix::Context: break;
        case Matrix::AttnConv: suffix = "attn_conv_proj.weight"; break;
        case Matrix::Query: suffix = "attn_q.weight"; break;
        case Matrix::Key: suffix = "attn_k.weight"; break;
        case Matrix::Value: suffix = "attn_v.weight"; break;
        case Matrix::Output: suffix = "attn_output.weight"; break;
        case Matrix::FfnConv: suffix = "ffn_conv_proj.weight"; break;
        case Matrix::Gate: suffix = "ffn_gate.weight"; break;
        case Matrix::Up: suffix = "ffn_up.weight"; break;
        case Matrix::Down: suffix = "ffn_down.weight"; break;
        default: throw std::invalid_argument("unknown matrix");
        }
        if (!x || !y || rows <= 0 || input_width <= 0 || output_width <= 0 || input_width % 256 ||
            (matrix == Matrix::Context ? layer != -1 : (layer < 0 || layer >= 6)))
            throw std::invalid_argument("invalid CPU projection arguments");
        const auto& tensor = loader_.tensor(matrix == Matrix::Context ? "fc.weight" :
                                             "blk." + std::to_string(layer) + "." + suffix);
        if (tensor.shape.size() != 2 || tensor.shape[0] != uint64_t(input_width) ||
            tensor.shape[1] != uint64_t(output_width) || (tensor.type != 12 && tensor.type != 14))
            throw std::invalid_argument("CPU projection checkpoint shape or type mismatch");
        const size_t block_bytes = tensor.type == 12 ? 144 : 210;
        const size_t blocks = size_t(input_width) / 256;
        if (!tensor.data || tensor.bytes != size_t(output_width) * blocks * block_bytes)
            throw std::invalid_argument("CPU projection checkpoint byte count mismatch");
        std::vector<double> sums(static_cast<size_t>(rows), 0.0);
        // The device also quantizes each activation row before the weight pass.
        std::vector<Q8_1> quantized_activations(activations_q8_1_ ? static_cast<size_t>(rows) : 0);
        for (size_t r = 0; r < quantized_activations.size(); ++r)
            quantized_activations[r].assign(x + r * static_cast<size_t>(input_width), input_width);
        float decoded[256];
        for (int out = 0; out < output_width; ++out) {
            std::fill(sums.begin(), sums.end(), 0.0);
            for (size_t b = 0; b < blocks; ++b) {
                const uint8_t* block = tensor.data + (size_t(out) * blocks + b) * block_bytes;
                if (tensor.type == 12) strata::dequantize_q4_K(block, decoded);
                else strata::dequantize_q6_K(block, decoded);
                if (!activations_q8_1_) {
                    for (int r = 0; r < rows; ++r)
                        for (size_t j = 0; j < 256; ++j)
                            sums[size_t(r)] += double(decoded[j]) * x[size_t(r) * input_width + b * 256 + j];
                    continue;
                }
                for (int r = 0; r < rows; ++r) {
                    const Q8_1& quantized = quantized_activations[size_t(r)];
                    double total = 0.0;
                    // Apply one stored scale per 32 inputs. This double-precision
                    // calculation does not reproduce the native Q4_K dot product.
                    for (size_t sub = 0; sub < 8; ++sub) {
                        const size_t base = b * 256 + sub * 32;
                        double partial = 0.0;
                        for (size_t j = 0; j < 32; ++j)
                            partial += double(decoded[sub * 32 + j]) * double(quantized.values[base + j]);
                        total += partial * double(quantized.scales[base / 32]);
                    }
                    sums[size_t(r)] += total;
                }
            }
            for (int r = 0; r < rows; ++r) y[size_t(r) * output_width + out] = float(sums[size_t(r)]);
        }
    }
private:
    const herd::dflash2::Loader& loader_;
    const bool activations_q8_1_;
};

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) {
            std::fprintf(stderr, "usage: gguf_cpu_smoke CHECKPOINT.gguf\n");
            return 2;
        }
        herd::dflash2::Loader loader(argv[1]);
        const herd::dflash2::ModelWeights weights = herd::dflash2::assemble_model_weights(loader);

        require(weights.hidden == 2048, "checkpoint hidden width is not 2048");
        require(weights.intermediate == 6144, "checkpoint intermediate width is not 6144");
        require(weights.taps == 8, "checkpoint tap count is not 8");
        require(weights.layers.size() == 6, "checkpoint does not have six drafter layers");
        require(weights.context_norm.size() == size_t(weights.hidden), "context norm width wrong");
        require(weights.output_norm.size() == size_t(weights.hidden), "output norm width wrong");
        for (const auto& layer : weights.layers) {
            require(layer.attention_norm.size() == size_t(weights.hidden), "attention norm width wrong");
            require(layer.ffn_norm.size() == size_t(weights.hidden), "ffn norm width wrong");
            // Exact per-head and per-base widths are the contract of
            // assemble_model_weights (head_dim, and 2*kernel*hidden for each
            // conv base); assert them here so a change in that contract fails
            // this test rather than silently shrinking the CPU path.
            require(layer.query_norm.size() == size_t(weights.head_dim), "query norm width wrong");
            require(layer.key_norm.size() == size_t(weights.head_dim), "key norm width wrong");
            require(layer.attention_conv_base.size() == size_t(2 * weights.kernel * weights.hidden), "attention conv base width wrong");
            require(layer.ffn_conv_base.size() == size_t(2 * weights.kernel * weights.hidden), "ffn conv base width wrong");
        }

        size_t finite = 0;
        for (const float* block : {weights.context_norm.data(), weights.output_norm.data()})
            for (int i = 0; i < weights.hidden; ++i) {
                if (!std::isfinite(block[i])) throw std::runtime_error("assembled norm is non-finite");
                ++finite;
            }
        for (const auto& layer : weights.layers)
            for (const std::vector<float>* v : {&layer.attention_norm, &layer.ffn_norm,
                                                &layer.query_norm, &layer.key_norm,
                                                &layer.attention_conv_base, &layer.ffn_conv_base})
                for (const float value : *v) {
                    if (!std::isfinite(value)) throw std::runtime_error("assembled parameter is non-finite");
                    ++finite;
                }

        const HostMatrices matrices(loader);
        const int context_rows = 4, block_rows = 3;
        const auto features = activations(size_t(context_rows) * weights.taps * weights.hidden, 0.125f);
        const auto embedding = activations(size_t(block_rows) * weights.hidden, -0.125f);
        std::vector<int64_t> context_positions, block_positions;
        for (int i = 0; i < context_rows; ++i) context_positions.push_back(int64_t(200 + i));
        for (int i = 0; i < block_rows; ++i) block_positions.push_back(int64_t(300 + i));

        const auto first = herd::dflash2::forward(weights, matrices, features.data(), context_rows,
                                                 context_positions.data(), embedding.data(),
                                                 block_rows, block_positions.data());
        require(first.size() == size_t(block_rows) * weights.hidden, "forward output size wrong");
        for (const float value : first)
            if (!std::isfinite(value)) throw std::runtime_error("forward output is non-finite");
        const auto second = herd::dflash2::forward(weights, matrices, features.data(), context_rows,
                                                   context_positions.data(), embedding.data(),
                                                   block_rows, block_positions.data());
        require(second.size() == first.size(), "repeat output size wrong");
        for (size_t i = 0; i < first.size(); ++i)
            require(first[i] == second[i], "forward is not bit-identical across identical calls");

        // Compare two CPU paths. This does not identify the source of a GPU
        // discrepancy or bound the GPU error.
        const HostMatrices quantized_matrices(loader, true);
        const auto third = herd::dflash2::forward(weights, quantized_matrices, features.data(), context_rows,
                                                  context_positions.data(), embedding.data(),
                                                  block_rows, block_positions.data());
        double worst = 0.0;
        for (size_t i = 0; i < first.size(); ++i)
            worst = std::max(worst, std::fabs(double(first[i]) - double(third[i])));
        for (const float value : third)
            if (!std::isfinite(value)) throw std::runtime_error("q8_1-activation output is non-finite");

        std::printf("gguf_cpu_smoke: PASS layers=%zu hidden=%d taps=%d finite_params=%zu "
                    "forward_rows=%d bitwise=yes\n",
                    weights.layers.size(), weights.hidden, weights.taps, finite, block_rows);
        std::printf("gguf_cpu_smoke: q8_1_activation max_abs_delta=%.6f (float reference vs approximate quantized-activation reference)\n",
                    worst);
        std::printf("gguf_cpu_smoke: real Q4_K/Q6_K matrices, no GPU parity claim\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "gguf_cpu_smoke: %s\n", e.what());
        return 1;
    }
}
