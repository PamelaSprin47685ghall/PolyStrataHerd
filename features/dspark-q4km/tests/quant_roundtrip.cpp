#include <ggml.h>
#include <strata/quant/dequant.hpp>
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        std::vector<float> zero(256), decoded(256);
        std::vector<unsigned char> packed_zero(ggml_row_size(type, 256));
        if (ggml_quantize_chunk(type, zero.data(), packed_zero.data(), 0, 1, 256, nullptr) != packed_zero.size()) return 5;
        const auto zero_type = type == GGML_TYPE_Q4_K ? strata::quant::Type::Q4_K : strata::quant::Type::Q6_K;
        if (!strata::quant::dequant_row(zero_type, packed_zero.data(), decoded.data(), 256)) return 6;
        for (float v : decoded) if (!std::isfinite(v) || v != 0.0f) return 7;
        for (int n : {256, 512, 2304}) {
            std::vector<float> input(n), output(n);
            for (int i = 0; i < n; ++i) input[i] = 0.3f * std::sin(i * 0.17f) + 0.1f * std::cos(i * 0.031f);
            std::vector<unsigned char> packed(ggml_row_size(type, n));
            if (ggml_quantize_chunk(type, input.data(), packed.data(), 0, 1, n, nullptr) != packed.size()) return 1;
            const auto dt = type == GGML_TYPE_Q4_K ? strata::quant::Type::Q4_K : strata::quant::Type::Q6_K;
            if (!strata::quant::dequant_row(dt, packed.data(), output.data(), n)) return 2;
            double signal = 0, error = 0;
            for (int i = 0; i < n; ++i) {
                if (!std::isfinite(output[i])) return 3;
                signal += double(input[i]) * input[i];
                const double diff = input[i] - output[i]; error += diff * diff;
            }
            const double sqnr = 10 * std::log10(signal / error);
            std::printf("%s n=%d SQNR=%.2f dB\n", ggml_type_name(type), n, sqnr);
            if (sqnr < (type == GGML_TYPE_Q4_K ? 22.0 : 32.0)) return 4;
        }
    }
}
