#include "saw/value_precision_diagnostic.hpp"

#include <iostream>

using namespace herd::saw;
using namespace herd::saw::diagnostic;
namespace {
constexpr std::size_t dim = 256;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void close(double x, double y, const char* message) {
    require(std::abs(x-y)<1e-12,message);
}

template<class Error, class F> void rejects(F f) {
    try { f(); } catch (const Error&) { return; }
    throw std::runtime_error("expected exception");
}

PackedRow key(double score) {
    DenseRow row(dim);
    row[0] = score;
    row[128] = 7.;
    return encode(row, {}, Domain::rotated_post_rope);
}

void mixed_and_causal() {
    const std::vector<PackedRow> keys{key(0),key(1),key(7)};
    DenseRow rotated_q(dim);
    rotated_q[0] = 16.;
    const auto query = wht(rotated_q, 16);
    std::vector<DenseRow> values{DenseRow(dim),DenseRow(dim),{}};
    values[0][0] = 3.125;
    values[1][0] = -1.375;
    const auto want = (3.125 + std::exp(1.) * -1.375) / (1. + std::exp(1.));
    for (auto split : {1u,2u,256u}) {
        close(attend_s4_dense_v(query, keys, values, {0,4,8}, 4, split)[0], want,
              "causal prefix, native V, or online softmax");
        close(attend_s4_dense_v(query, keys, values, {0,4,8}, 2, split)[0], 3.125,
              "future V or K leaked");
    }
    rejects<std::invalid_argument>([&]{ attend_s4_dense_v(query,keys,values,{0,4,8},8); });
    rejects<std::invalid_argument>([&]{ attend_s4_dense_v(query,keys,values,{0,0,8},4); });
    values[0][0] = std::numeric_limits<double>::quiet_NaN();
    rejects<std::domain_error>([&]{ attend_s4_dense_v(query,keys,values,{0,4,8},4); });
}

void q8_and_gqa() {
    std::vector<std::int8_t> code(dim);
    std::vector<std::uint16_t> scale(dim/32);
    code[0] = 3;
    scale[0] = 0x3800; // 0.5
    code[31] = -4;
    scale[1] = 0x0001; // FP16 min positive subnormal
    code[32] = 3;
    scale[2] = 0.; // Q8 may have nonzero code against a rounded-to-zero scale
    code[64] = 127;
    auto vals = decode_poly_q8_v(code,scale);
    close(vals[0],1.5,"Q8 channel 0");
    close(vals[31],-2.,"Q8 channel 31");
    close(vals[32],std::ldexp(3.,-24),"Q8 channel 32 boundary and subnormal");
    close(vals[64],0.,"Q8 zero scale");
    scale[2] = 0x7c00;
    rejects<std::domain_error>([&]{ decode_poly_q8_v(code,scale); });
    scale[2] = 0x3800;
    code[64] = -128;
    rejects<std::domain_error>([&]{ decode_poly_q8_v(code,scale); });

    const KeyHeads keys{{key(0)}, {key(1)}};
    DenseRow negative = vals;
    negative[0] = -12.125;
    const ValueHeads v{{vals}, {negative}};
    const std::vector<DenseRow> q(16, DenseRow(dim, 1.));
    const auto out = attend_s4_dense_v_gqa(q,keys,v,{7},7);
    for (std::size_t h=0; h<16; ++h)
        close(out[h][0], h<8 ? 1.5 : -12.125, "16:2 contiguous GQA groups");
    rejects<std::invalid_argument>([&]{
        attend_s4_dense_v_gqa(std::vector<DenseRow>(15,DenseRow(dim)),keys,v,{7},7);
    });
}
}

int main() {
    mixed_and_causal();
    q8_and_gqa();
    std::cout << "SAW S4 K / higher precision V oracle passed\n";
}
