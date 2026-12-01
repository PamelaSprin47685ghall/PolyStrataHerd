#include "saw/attention.hpp"

#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace {
using namespace herd::saw;
constexpr std::size_t d = 256;
constexpr Format format{};
using Vec = std::vector<double>;
using Rows = std::vector<PackedRow>;

void equal(double actual, double expected, const char* diagnostic) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > 1e-12)
        throw std::runtime_error(diagnostic);
}

// An unobserved amplitude anchor selects the exact power-of-two/half-integer
// S4 scale for each row. Channel 128 never contributes to the test score.
PackedRow scalar(double value, double scale, Domain domain) {
    Vec row(d);
    row[0] = value;
    row[128] = 7 * scale;
    auto packed = encode(row, format, domain);
    equal(decode(packed)[0], value, "fixture lost its exact scalar in S4");
    return packed;
}

Vec query() {
    Vec rotated(d);
    rotated[0] = 16;
    return wht(rotated, format.hadamard);
}

void future_row_exclusion() {
    const Rows keys{
        scalar(0, 1, Domain::rotated_post_rope),
        scalar(0, 1, Domain::rotated_post_rope),
        scalar(16, 4, Domain::rotated_post_rope)
    };
    const Rows values{
        scalar(1, 1, Domain::value),
        scalar(3, 1, Domain::value),
        scalar(100, 20, Domain::value)
    };
    for (const std::size_t split : {1, 2, 3, 256}) {
        const auto output = attention(query(), keys, values, {0, 1, 2}, 1, split);
        equal(output.at(0), 2, "future row leaked into attention");
    }
}

void self_row_inclusion() {
    const Rows keys(3, scalar(0, 1, Domain::rotated_post_rope));
    const Rows values{
        scalar(1, 1, Domain::value),
        scalar(3, 1, Domain::value),
        scalar(9, 1.5, Domain::value)
    };
    for (const std::size_t split : {1, 2, 3, 256}) {
        const auto output = attention(query(), keys, values, {0, 1, 2}, 2, split);
        equal(output.at(0), 13.0/3.0, "self row was excluded from attention");
    }
}

void gqa_groups() {
    // The CPU attention API consumes one *physical* KV head. This fixture
    // drives that entry point through a reference dispatcher, not the live
    // engine's dispatch. A runtime adapter must pass the same control itself.
    const std::array<Rows, 2> keys{{
        {scalar(0, 1, Domain::rotated_post_rope)},
        {scalar(0, 1, Domain::rotated_post_rope)}
    }};
    const std::array<Rows, 2> values{{
        {scalar(5, 1, Domain::value)},
        {scalar(-7, 1, Domain::value)}
    }};
    std::array<double, 16> result{};
    for (std::size_t h = 0; h < result.size(); ++h) {
        const auto kv_head = h / (result.size() / values.size());
        result[h] = attention(query(), keys.at(kv_head), values.at(kv_head), {101}, 101).at(0);
    }
    equal(result[7], 5, "GQA boundary h7 crossed into the second KV group");
    equal(result[8], -7, "GQA boundary h8 stayed in the first KV group");
    const std::array<double, 16> expected{{5,5,5,5,5,5,5,5,-7,-7,-7,-7,-7,-7,-7,-7}};
    for (std::size_t h = 0; h < result.size(); ++h)
        equal(result[h], expected[h], "GQA group cross-talk");
}
}

int main() {
    try {
        future_row_exclusion();
        self_row_inclusion();
        gqa_groups();
        std::cout << "PASS SAW future masking, inclusive self row, and 16:2 GQA fixture\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return EXIT_FAILURE;
    }
}
