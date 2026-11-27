// Pins the quantized projection path (the production one) against the plain
// F32 path fed with the very same dequantized values. Any row-offset, block-size
// or byte-arithmetic error in row() makes the two selections diverge.
#include <dflash2/selector.hpp>
#include <strata/artifact/dequant.hpp>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace herd::dflash2;

namespace {
void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

// One Q4_K super-block: d = 1.0 (fp16 0x3C00), dmin = 0, varied scales and qs.
void make_block(unsigned char* block, unsigned seed) {
    std::memset(block, 0, 144);
    block[0] = 0x00;
    block[1] = 0x3C;
    for (int i = 4; i < 16; ++i) block[i] = static_cast<unsigned char>(0x21 + seed * 3);
    for (int i = 16; i < 144; ++i) block[i] = static_cast<unsigned char>((i * 7 + seed * 29) & 0xFF);
}
}

int main() {
    try {
        constexpr int width = 256, rank = 2, vocab = 4, positions = 3, top_k = 3;
        std::vector<unsigned char> blocks(size_t(144) * rank);
        make_block(blocks.data(), 0);
        make_block(blocks.data() + 144, 1);

        // The F32 twin holds exactly what the quantized rows dequantize to.
        std::vector<float> expected(size_t(width) * rank);
        for (int r = 0; r < rank; ++r)
            strata::dequantize_q4_K(blocks.data() + size_t(r) * 144, expected.data() + size_t(r) * width);
        bool varied = false;
        for (size_t i = 1; i < expected.size(); ++i) varied |= expected[i] != expected[0];
        check(varied, "Q4_K fixture is degenerate");

        std::vector<float> pred(size_t(rank) * vocab), succ(size_t(rank) * vocab);
        for (int t = 0; t < vocab; ++t) {
            pred[size_t(t) * rank + 0] = 0.5f * float(t);
            pred[size_t(t) * rank + 1] = -0.25f * float(t);
            succ[size_t(t) * rank + 0] = 1.0f - 0.1f * float(t);
            succ[size_t(t) * rank + 1] = 0.75f + 0.05f * float(t);
        }
        std::vector<float> hidden(size_t(positions) * width);
        for (size_t i = 0; i < hidden.size(); ++i) hidden[i] = 0.001f * float(i) - 0.25f;

        std::vector<float> scores(size_t(positions) * vocab);
        for (int p = 0; p < positions; ++p)
            for (int t = 0; t < vocab; ++t) scores[size_t(p) * vocab + t] = 0.9f * float(t) - 0.3f * float(p);

        const TensorView quantized{"selector_hidden.weight", blocks.data(), blocks.size(), 12,
                                   {uint64_t(width), uint64_t(rank)}};
        const TensorView plain{"selector_hidden.weight", reinterpret_cast<const unsigned char*>(expected.data()),
                               expected.size() * sizeof(float), 0, {uint64_t(width), uint64_t(rank)}};
        const TensorView predecessor{"selector_predecessor.weight", reinterpret_cast<const unsigned char*>(pred.data()),
                                     pred.size() * sizeof(float), 0, {uint64_t(rank), uint64_t(vocab)}};
        const TensorView successor{"selector_successor.weight", reinterpret_cast<const unsigned char*>(succ.data()),
                                   succ.size() * sizeof(float), 0, {uint64_t(rank), uint64_t(vocab)}};

        Selector quantized_selector(quantized, predecessor, successor, top_k);
        Selector plain_selector(plain, predecessor, successor, top_k);
        const float uniforms[positions] = {0.15f, 0.55f, 0.95f};
        for (float temperature : {0.0f, 0.7f, 1.0f}) {
            const auto a = quantized_selector.select(hidden.data(), scores.data(), positions, 2,
                                                     temperature, temperature > 0 ? uniforms : nullptr);
            const auto b = plain_selector.select(hidden.data(), scores.data(), positions, 2,
                                                 temperature, temperature > 0 ? uniforms : nullptr);
            check(a.size() == b.size() && a.size() == size_t(positions), "position count mismatch");
            for (size_t p = 0; p < a.size(); ++p) {
                check(a[p].candidates == b[p].candidates, "candidate mismatch between quantized and F32 rows");
                check(a[p].token == b[p].token, "token mismatch between quantized and F32 rows");
                check(a[p].scores.size() == b[p].scores.size(), "score count mismatch");
                for (size_t i = 0; i < a[p].scores.size(); ++i) {
                    if (std::memcmp(&a[p].scores[i], &b[p].scores[i], sizeof(float)) != 0)
                        throw std::runtime_error("score differs between quantized and F32 projection rows");
                }
                check(a[p].probabilities.size() == b[p].probabilities.size(), "probability count mismatch");
                for (size_t i = 0; i < a[p].probabilities.size(); ++i) {
                    if (std::memcmp(&a[p].probabilities[i], &b[p].probabilities[i], sizeof(float)) != 0)
                        throw std::runtime_error("probability differs between quantized and F32 projection rows");
                }
            }
        }
        std::puts("dflash2 selector Q4_K row parity passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "selector quantized test: %s\n", e.what());
        return 1;
    }
}
