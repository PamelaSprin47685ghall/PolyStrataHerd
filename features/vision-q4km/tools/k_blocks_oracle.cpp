// Decode the Python encoder's bytes twice, with the vision reader and with
// the independent upstream ggml-layout implementation.
#include "k_blocks.h"
#include "strata/quant/dequant.hpp"
#include "strata/quant/fp16.hpp"
#include <array>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    const uint32_t type = std::stoul(argv[1]);
    const int bytes = vision_q4km::block_bytes(type);
    if (!bytes) return 1;
    alignas(8) std::array<uint8_t, 210> raw;
    std::array<float, 256> reference;
    while (std::cin.read(reinterpret_cast<char*>(raw.data()), bytes)) {
        if (!strata::quant::dequant_row(static_cast<strata::quant::Type>(type), raw.data(), reference.data(), reference.size())) return 2;
        for (int i = 0; i < 256; ++i) {
            if (vision_q4km::value(raw.data(), i, type, strata::quant::fp16_to_fp32) != reference[i]) return 3;
        }
        std::cout.write(reinterpret_cast<const char*>(reference.data()), sizeof(reference));
    }
    return std::cin.gcount() != 0;
}
