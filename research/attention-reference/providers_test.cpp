#include "bfla_v2/reference.hpp"
#include "saw/attention.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

int main() {
    using namespace herd;
    constexpr bfla_v2::Epoch epoch = 8;
    const saw::Format format{};
    std::vector<saw::PackedRow> packed_k, packed_v;
    std::vector<std::uint64_t> positions;
    std::vector<bfla_v2::KeyValue> decoded;
    std::vector<double> q(256);
    for (std::size_t j = 0; j < q.size(); ++j) q[j] = std::cos(double(j) * 0.09);
    for (bfla_v2::Position pos = 0; pos < 12; ++pos) {
        std::vector<double> k(256), v(256);
        for (std::size_t j = 0; j < 256; ++j) {
            k[j] = std::cos(double(j + 1) * (pos + 1) * 0.03);
            v[j] = std::sin(double(j + 1) * (pos + 3) * 0.02);
        }
        // A deliberately high future score within the last visible block.
        if (pos == 7) for (std::size_t j = 0; j < k.size(); ++j) k[j] = 100.0 * q[j];
        packed_k.push_back(saw::encode_key(k, format));
        packed_v.push_back(saw::encode_value(v, format, true));
        decoded.push_back({pos, saw::decode(packed_k.back()), saw::decode(packed_v.back())});
        positions.push_back(pos);
    }
    bfla_v2::Config cfg;
    cfg.block_size = 4;
    cfg.protected_tail_rows = 0;
    std::vector<bfla_v2::Block> blocks{{0,0,3,4,epoch},{1,4,7,4,epoch},{2,8,11,4,epoch}};
    auto qrot = saw::wht(q, format.hadamard);
    for (const auto pos : {0u, 3u, 6u, 7u, 11u}) {
        const bfla_v2::Request req{pos,pos,11,epoch,bfla_v2::CallMode::prefill};
        const auto support = bfla_v2::plan_support(cfg, req, blocks, {0., 1., 100.});
        const auto sparse = bfla_v2::attention_reference(pos,qrot,decoded,support,4,1./16.,epoch);
        const auto rotated_back = saw::wht(sparse.value, format.hadamard);
        const auto dense = saw::attention(q, packed_k, packed_v, positions, pos, 3);
        if (std::abs(sparse.retained_mass - 1.) > 1e-12) return EXIT_FAILURE;
        for (std::size_t j = 0; j < dense.size(); ++j) {
            if (std::abs(rotated_back[j] - dense[j]) > 1e-11) {
                std::cerr << "Full support mismatch at absolute position " << pos << ", channel " << j << '\n';
                return EXIT_FAILURE;
            }
        }
    }
    return EXIT_SUCCESS;
}
