#include "hachiware/reference.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using namespace herd::hachiware;

void check(bool value, const char* reason) {
    if (!value) throw std::runtime_error(reason);
}

template<class F> void reject(F fn) {
    try { fn(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid input was accepted");
}

void close(double a, double b, double tol = 1e-11) {
    if (!std::isfinite(a) || std::abs(a - b) > tol)
        throw std::runtime_error("numerical mismatch");
}

void orthogonal(const Matrix& a) {
    for (std::size_t k = 0; k < a.cols; ++k)
        for (std::size_t l = 0; l < a.cols; ++l) {
            double sum = 0.;
            for (std::size_t i = 0; i < a.rows; ++i)
                sum += a.elements[i * a.cols + k] * a.elements[i * a.cols + l];
            close(sum, k == l ? 1. : 0.);
        }
}

void reconstruct_equal(const Matrix& x) {
    const auto f = factorize(x, std::min(x.rows, x.cols));
    orthogonal(f.a);
    for (std::size_t row = 0; row < x.rows; ++row) {
        const auto actual = reconstruct_head(f, row, 0, x.cols);
        for (std::size_t j = 0; j < x.cols; ++j)
            close(actual[j], x.elements[row * x.cols + j]);
    }
}

void test_factor() {
    reconstruct_equal({2, 4, {4, 2, 0, 1, 7, 6, -2, 9}});
    reconstruct_equal({4, 2, {1, 2, 2, 4, 3, 6, 0, 0}});
    reconstruct_equal({2, 4, std::vector<double>(8)});
    reconstruct_equal({4, 2, {1, 2, 3, 4, -1, 1, 4, -3}});
    reconstruct_equal({3, 4, {1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2}});
    std::mt19937 generator(20261129);
    for (std::size_t n = 1; n < 15; ++n)
        for (std::size_t d = 1; d < 15; ++d) {
            Matrix random{n, d, std::vector<double>(n * d)};
            for (auto& x : random.elements) x = static_cast<int>(generator() % 101) - 50;
            reconstruct_equal(random);
        }
    // Known singular values 4,3,0 with rotated rows and columns. Rank-1 optimum
    // must retain singular energy 16 and lose exactly 9.
    const double c = std::sqrt(.5);
    Matrix x{3, 3, {4 * c, 4 * c, 0, -3 * c, 3 * c, 0, 0, 0, 0}};
    const auto r = factorize(x, 1);
    double err2 = 0.;
    for (std::size_t i = 0; i < x.rows; ++i) {
        const auto y = reconstruct_head(r, i, 0, 3);
        for (std::size_t j = 0; j < x.cols; ++j)
            err2 += std::pow(x.elements[i * x.cols + j] - y[j], 2.);
    }
    close(err2, 9.);
    reject([&] { (void)factorize(x, 4); });
    reject([] { (void)factorize({5, 1, {1., 2.}}, 1); });
    reject([] { (void)factorize({1, 1, {std::numeric_limits<double>::infinity()}}, 1); });
    reject([] { (void)factorize({513, 1, std::vector<double>(513)}, 1); });
    reject([&] { (void)reconstruct_head(r, 1, 1, 2); });
}

void test_routing() {
    const std::vector<QueryScore> scores{
        {5, 2, 1, .8, 12}, {5, 0, 0, .6, 12}, {5, 1, 0, 1., 12}, {5, 3, 1, .7, 12},
        {2, 0, 1, .8, 12}, {2, 3, 0, .9, 12}, {2, 2, 1, .8, 12}, {2, 1, 0, .7, 12},
    };
    const auto ranking = aggregate_scores(scores, 4, 2);
    check(ranking.size() == 4, "physical heads duplicated");
    check(ranking[0].id == HeadId{2, 0} && ranking[1].id == HeadId{2, 1} &&
          ranking[2].id == HeadId{5, 0}, "nondeterministic calibrated ordering");
    close(ranking[2].mean, .8);
    close(ranking[2].maximum, 1.);
    close(ranking[2].variance, .04);
    const auto anchors = choose_anchors(ranking, 1, 2, .01);
    check(anchors == std::vector<HeadId>({{2, 0}, {2, 1}}), "wrong same-layer pair");

    auto invalid = scores;
    invalid[0].samples = 0;
    reject([&] { (void)aggregate_scores(invalid, 4, 2); });
    invalid = scores;
    invalid[0].q_head = invalid[2].q_head;
    reject([&] { (void)aggregate_scores(invalid, 4, 2); });
    invalid = scores;
    invalid.pop_back();
    reject([&] { (void)aggregate_scores(invalid, 4, 2); });
    invalid = scores;
    invalid[0].kv_head = 0;
    reject([&] { (void)aggregate_scores(invalid, 4, 2); });
    reject([&] { (void)choose_anchors({ranking[0], ranking[2]}, 2, 2, .2); });
}

void test_reconstruct_and_gather() {
    const Matrix k{3, 4, {1, 2, 3, 4, -1, 2, -3, 4, -1, -2, -3, -4}};
    const Matrix v{3, 4, {1, 2, 3, 4, 2, 4, 6, 8, 3, 6, 9, 12}};
    const auto factors = factorize_kv(k, v, 2, 3, 1);
    check(factors.keys.a.cols == 3 && factors.values.a.cols == 1, "ranks were not independent");
    const std::vector<TokenId> positions{1, 4, 9};
    const std::vector<TokenId> selected{9, 1};
    // A deliberately simple external 2D rotation, with a different absolute
    // angle per logical ID. Correctness is not inferred for Sage/YaRN.
    const auto rope = [](TokenId pos, std::vector<double>& x) {
        const auto a = x[0];
        const auto b = x[1];
        const auto theta = static_cast<double>(pos) / 16.;
        x[0] = a * std::cos(theta) - b * std::sin(theta);
        x[1] = a * std::sin(theta) + b * std::cos(theta);
    };
    const auto rows = reconstruct_active(factors, {5, 1}, 1, positions, selected, 10, rope);
    check(rows.positions == std::vector<TokenId>({1, 9}), "lost logical positions");
    for (std::size_t index = 0; index < rows.positions.size(); ++index) {
        const auto i = 2 * index;
        std::vector<double> expected{ k.elements[4 * i + 2], k.elements[4 * i + 3] };
        rope(rows.positions[index], expected);
        close(rows.keys[i], expected[0]);
        close(rows.keys[i + 1], expected[1]);
        close(rows.values[i], v.elements[4 * i + 2]);
        close(std::hypot(rows.keys[i], rows.keys[i + 1]),
              std::hypot(k.elements[4 * i + 2], k.elements[4 * i + 3]));
        close(rows.values[i + 1], v.elements[4 * i + 3]);
    }
    reject([&] { (void)reconstruct_active(factors, {5, 1}, 1, positions, {3}, 10, rope); });
    reject([&] { (void)reconstruct_active(factors, {5, 1}, 1, positions, selected, 9, rope); });
    reject([&] { (void)reconstruct_active(factors, {5, 1}, 1, positions, selected, 10, {}); });
    reject([&] { (void)factorize_kv(k, {1, 1, {1.}}, 2, 1, 1); });

    const auto order = anchor_order({{0, -1}, {2, 9}, {3, 9}, {4, 3}, {7, -2}, {9, 100}},
                                    {0, 7}, 10);
    check(order == std::vector<TokenId>({0, 7, 9, 2, 3, 4}), "mandatory/tie ordering");
    const HeadRows eb{{6, 0}, 1, {0, 3, 4, 7}, {1, 2, 3, 4}, {-4, -3, -2, -1}};
    const auto kept = gather_eb_rows(eb, order, {7}, 2, 10);
    check(kept.positions == std::vector<TokenId>({0, 7}), "lost priority or logical order");
    check(kept.keys == std::vector<double>({1, 4}) &&
          kept.values == std::vector<double>({-4, -1}), "gather did not preserve row identity");
    const auto more = gather_eb_rows(eb, order, {0, 7}, 3, 10);
    check(more.positions == std::vector<TokenId>({0, 3, 7}), "did not skip evicted positions");
    // When mandatory IDs fill κ, even a retained higher-affinity row is excluded.
    check(gather_retained(order, eb.positions, {3, 7}, 2, 10) ==
          std::vector<TokenId>({3, 7}), "optional row exceeded mandatory-filled budget");
    // Budget bigger than the surviving population must not invent replacements.
    check(gather_eb_rows(eb, order, {7}, 6, 10).positions == eb.positions,
          "EB budget above surviving coverage must return exactly the survivors");
    reject([&] { (void)gather_retained(order, eb.positions, {1}, 2, 10); });
    reject([&] { (void)gather_retained({0, 7}, eb.positions, {}, 3, 10); });
    reject([&] { (void)gather_retained(order, eb.positions, {0, 7}, 1, 10); });
    reject([&] { (void)anchor_order({{10, 9}}, {}, 10); });
    reject([&] { (void)anchor_order({{2, 9}, {2, 8}}, {}, 10); });
}

void test_publication() {
    const HeadRows head{{1, 2}, 1, {1, 3}, {1., 3.}, {1., 3.}};
    const ActiveBank original{7, 3, 4, {head}};
    ActiveBanks banks(original);
    auto read = banks.acquire();
    auto next = original;
    next.epoch++;
    next.visible_exclusive++;
    next.heads[0].positions.push_back(4);
    next.heads[0].keys.push_back(4.);
    next.heads[0].values.push_back(4.);
    check(!banks.publish(read, next, {7, 3, 4}), "speculative bank published");
    check(!banks.publish(read, next, {7, 4, 4}), "uncommitted positions published");
    auto wrong_generation = next;
    wrong_generation.generation++;
    check(!banks.publish(read, wrong_generation, {7, 4, 5}), "foreign generation published");
    auto wrong_geometry = next;
    wrong_geometry.heads[0].head = {2, 3};
    check(!banks.publish(read, wrong_geometry, {7, 4, 5}), "changed geometry published");
    auto broken = next;
    broken.heads[0].positions.back() = 5;
    reject([&] { (void)banks.publish(read, broken, {7, 4, 5}); });
    check(banks.acquire() == read, "failed transaction replaced active snapshot");

    std::atomic<unsigned> accepted{0};
    auto writer = [&] {
        if (banks.publish(read, next, {7, 4, 5})) ++accepted;
    };
    std::thread one(writer);
    std::thread two(writer);
    one.join();
    two.join();
    check(accepted == 1, "stale update was not rejected");
    check(banks.acquire()->heads[0].keys.size() == 3 &&
          read->heads[0].keys.size() == 2, "snapshot changed mid-read");
    ActiveBanks other(original);
    check(!banks.publish(other.acquire(), next, {7, 4, 5}), "foreign snapshot accepted");
}
} // namespace

int main() {
    try {
        test_factor();
        test_routing();
        test_reconstruct_and_gather();
        test_publication();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
