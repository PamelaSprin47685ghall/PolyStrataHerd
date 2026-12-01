#include "saw/attention.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>

using namespace herd::saw;
using Vec = std::vector<double>;
void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}
template<class Exception, class Fn> void rejects(Fn fn, const std::string& why) {
    try { fn(); } catch (const Exception&) { return; }
    throw std::runtime_error("did not reject " + why);
}
void close_vec(const Vec& got, const Vec& want, double tol) {
    require(got.size() == want.size(), "width");
    for (std::size_t i = 0; i < got.size(); ++i)
        require(std::abs(got[i] - want[i]) <= tol,
                "component " + std::to_string(i) + " differs: " + std::to_string(got[i] - want[i]));
}
Vec explicit_wht(const Vec& x, std::size_t n) {
    Vec out(x.size());
    for (std::size_t i = 0; i < x.size(); ++i)
        for (std::size_t j = 0; j < n; ++j) {
            std::size_t bits = j & (i % n);
            int sign = 1;
            while (bits) { bits &= bits - 1; sign = -sign; }
            out[i] += sign * x[(i / n) * n + j] / std::sqrt(static_cast<double>(n));
        }
    return out;
}
void row_contract() {
    const Format f{16, 32, Scale::f16};
    Vec x(32, 0.);
    x[0] = -7.; x[1] = 7.; x[2] = -1.; x[3] = 0.; x[4] = .5; x[5] = 1.5;
    x[6] = -2.5; x[7] = -3.5;
    auto p = encode(x, f, Domain::value);
    require(p.scales == std::vector<std::uint8_t>({0, 0x3c}), "FP16 LE 1.0");
    require(p.codes[0] == 0x79 && p.codes[1] == 0x0f &&
            p.codes[2] == 0x20 && p.codes[3] == 0xce, "signed packed RNE");
    x[4] = 0.; x[5] = 2.; x[6] = -2.; x[7] = -4.;
    close_vec(decode(p), x, 0.);
    p.codes[0] = 8;
    rejects<std::domain_error>([&] { decode(p); }, "reserved nibble");
    p.codes[0] = 0;
    p.scales = {0, 0x80};
    rejects<std::domain_error>([&] { decode(p); }, "negative scale");
    p.scales = {0, 0};
    rejects<std::domain_error>([&] { decode(p); }, "zero scale");
    p.scales = {0, 0x7c};
    rejects<std::domain_error>([&] { decode(p); }, "infinite scale");
    p.scales = {0};
    rejects<std::invalid_argument>([&] { decode(p); }, "wrong scale length");
    x.assign(32, 1e-15);
    p = encode(x, f, Domain::value);
    require(p.scales == std::vector<std::uint8_t>({1,0}), "tiny positive FP16 subnormal");
    close_vec(decode(p), Vec(32,0.), 0.);
    x.assign(32,0.);
    p = encode(x, f, Domain::value);
    require(p.scales == std::vector<std::uint8_t>({0,0x3c}), "canonical all-zero scale");
    x[0] = std::numeric_limits<double>::infinity();
    rejects<std::domain_error>([&] { encode(x, f, Domain::value); }, "infinite input");
    x[0] = std::numeric_limits<double>::quiet_NaN();
    rejects<std::domain_error>([&] { encode(x, f, Domain::value); }, "NaN input");
    x[0] = 65520. * 7.;
    rejects<std::overflow_error>([&] { encode(x, f, Domain::value); }, "FP16 rounding overflow");
    x[0] = 65519. * 7.;
    p = encode(x, f, Domain::value);
    require(p.scales == std::vector<std::uint8_t>({0xff,0x7b}), "largest finite FP16 scale");
    x[0] = 7. * (1. + 1. / 2048);
    p = encode(x, f, Domain::value);
    require(p.scales == std::vector<std::uint8_t>({0,0x3c}), "halfway scale ties to even");
    x[0] = std::nextafter(x[0], std::numeric_limits<double>::infinity());
    p = encode(x, f, Domain::value);
    require(p.scales == std::vector<std::uint8_t>({1,0x3c}), "above halfway scale");
    x[0] = 7.;
    const Format f32{16,32,Scale::f32};
    p = encode(x, f32, Domain::value);
    require(p.scales == std::vector<std::uint8_t>({0,0,0x80,0x3f}), "FP32 LE 1.0");
    x[0] = std::numeric_limits<double>::max();
    rejects<std::overflow_error>([&] { encode(x, f32, Domain::value); }, "FP32 overflow");
    rejects<std::invalid_argument>([&] { encode(Vec(33), f, Domain::value); }, "invalid head width");
}
void layout_and_rotation() {
    Vec x(256), y(256);
    std::mt19937_64 rand(20261129);
    std::uniform_real_distribution<double> dist(-4.,4.);
    for (double& o : x) o = dist(rand);
    for (double& o : y) o = dist(rand);
    for (std::size_t b : {16,32,64}) {
        const auto hx = wht(x,b), hy = wht(y,b);
        close_vec(hx, explicit_wht(x,b), 2e-14);
        close_vec(wht(hx,b), x, 1e-14);
        require(std::abs(std::inner_product(hx.begin(),hx.end(),hy.begin(),0.) -
                         std::inner_product(x.begin(),x.end(),y.begin(),0.)) < 3e-12, "Q/K inner product");
    }
    for (std::size_t g : {32,64,256}) {
        const auto p = encode_key(x, {16,g,Scale::f16});
        require(p.codes.size() == 128 && p.scales.size() == 512/g, "physical head layout");
        require(4 * (p.codes.size() + p.scales.size()) == 512 + 2048/g, "two K/V heads bytes");
    }
    rejects<std::invalid_argument>([&] { wht(x, 48); }, "non-SAW WHT block");
}
void attention_contract() {
    const Format f{};
    Vec q(256);
    std::vector<Vec> k(5,Vec(256)), v(k);
    for (std::size_t i = 0; i < q.size(); ++i) {
        q[i] = 0.25 * static_cast<double>(static_cast<int>(i % 17) - 8);
        for (std::size_t j = 0; j < k.size(); ++j) {
            k[j][i] = std::cos((i + j) * 0.013);
            v[j][i] = std::sin((i + j * 17) * 0.11) * (j == 4 ? 1000. : 1.);
        }
    }
    for (bool rotate : {false, true}) {
        std::vector<PackedRow> pk,pv;
        for (std::size_t j = 0; j < k.size(); ++j) {
            pk.push_back(encode_key(k[j], f));
            pv.push_back(encode_value(v[j], f, rotate));
        }
        Vec expected(256), scores(4);
        for (std::size_t j = 0; j < scores.size(); ++j) {
            const auto dn = explicit_wht(decode(pk[j]),16);
            scores[j] = std::inner_product(q.begin(), q.end(), dn.begin(), 0.) / 16.;
        }
        const auto peak = *std::max_element(scores.begin(), scores.end());
        double sum = 0.;
        for (std::size_t j = 0; j < scores.size(); ++j) {
            auto dv = decode(pv[j]);
            if (rotate) dv = explicit_wht(dv, 16);
            const double w = std::exp(scores[j] - peak);
            sum += w;
            for (std::size_t i = 0; i < expected.size(); ++i) expected[i] += w * dv[i];
        }
        for (double& x : expected) x /= sum;
        const std::vector<std::uint64_t> pos{4,5,10,19,22};
        for (std::size_t split : {1,2,3,9})
            close_vec(attention(q,pk,pv,pos,20,split), expected, 2e-13);
        rejects<std::invalid_argument>([&] { attention(q,pk,pv,pos,3); }, "all keys masked");
        rejects<std::invalid_argument>([&] { attention(q,pk,pv,{4,5,10,10,22},20); }, "duplicate key pos");
        pk[0].domain = Domain::post_rope;
        rejects<std::invalid_argument>([&] { attention(q,pk,pv,pos,20); }, "K in wrong domain");
    }
    Partial a,b;
    accumulate(a,-3000.,{10.,2.});
    accumulate(b,20000.,{1.,2.});
    close_vec(finalize(merge(a,b)),{1.,2.},0.);
    rejects<std::invalid_argument>([] { finalize(Partial{}); }, "empty partial");
}
int main() {
    try {
        row_contract();
        layout_and_rotation();
        attention_contract();
        std::cout << "PASS SAW S4 format, WHT, causal split/merge and negative contracts\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return EXIT_FAILURE;
    }
}
