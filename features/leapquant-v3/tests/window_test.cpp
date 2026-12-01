#include "leapquant/window.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

using namespace herd::leapquant;
namespace {
void require(bool b, const char* what) { if (!b) throw std::runtime_error(what); }
template <class E, class F> void rejects(F f, const char* what) {
  try { f(); } catch (const E&) { return; }
  throw std::runtime_error(what);
}
void close(const Vector& a, const Vector& b, double tol, const char* what) {
  require(a.size() == b.size(), what);
  for (std::size_t i = 0; i < a.size(); ++i)
    if (!(std::abs(a[i] - b[i]) <= tol * (1 + std::abs(b[i]))))
      throw std::runtime_error(std::string(what) + " index " + std::to_string(i));
}
Vector randvec(std::mt19937_64& rng, std::size_t n) {
  std::normal_distribution<double> sample;
  Vector out(n);
  for (auto& x : out) x = sample(rng);
  return out;
}
StepInput input(std::mt19937_64& rng, std::size_t i, std::size_t rows, std::size_t cols) {
  auto key = randvec(rng, rows);
  double norm = 0;
  for (double x : key) norm = std::hypot(norm, x);
  for (auto& x : key) x /= norm;
  constexpr double alphas[]{1, .97, 1e-300, 0, .95, .9};
  constexpr double betas[]{0, 1, .6, .4};
  return {alphas[i % 6], betas[i % 4], std::move(key), randvec(rng, cols), randvec(rng, rows)};
}
void same(const Window& a, const Window& b) {
  require(a.position() == b.position(), "position changed");
  require(a.boundary_position() == b.boundary_position(), "boundary position changed");
  require(a.boundary().codes() == b.boundary().codes(), "boundary codes changed");
  require(a.boundary().quant_scale() == b.boundary().quant_scale(), "quant scale changed");
  require(a.boundary().row_scales() == b.boundary().row_scales(), "row scales changed");
  require(a.boundary().left_factors() == b.boundary().left_factors(), "left factors changed");
  require(a.boundary().right_factors() == b.boundary().right_factors(), "right factors changed");
  require(a.journal().size() == b.journal().size(), "phase changed");
  for (std::size_t i = 0; i < a.journal().size(); ++i) {
    require(a.journal()[i].alpha == b.journal()[i].alpha, "alpha changed");
    require(a.journal()[i].key == b.journal()[i].key, "key changed");
    require(a.journal()[i].delta == b.journal()[i].delta, "delta changed");
  }
}
void recurrence() {
  const Matrix hand(2, 3, {1, 2, 3, 4, 5, 6});
  const auto d = dense_step(hand, {.5, .5, {1, 0}, {4, 6, 8}, {0, 2}});
  close(d.update.delta, {1.75, 2.5, 3.25}, 0, "delta orientation and gate");
  close(d.state.values(), {2.25, 3.5, 4.75, 2, 2.5, 3}, 0, "orientation and decay");
  close(d.output, {4, 5, 6}, 0, "updated state output");
  for (std::size_t w : {1, 2, 8, 16, 17, 32, 64}) {
    std::mt19937_64 rng(20261129 + w);
    Window s(Matrix(12, 10, randvec(rng, 120)), {w, 2, true}, 100);
    for (std::size_t i = 0; i < 3 * w; ++i) {
      const auto t = input(rng, i, 12, 10);
      const auto target = dense_step(s.materialize(), t);
      close(s.advance(t), target.output, 1e-11, "rank-one readout vs dense");
      require(s.position() == 101 + i, "position");
      if ((i + 1) % w) {
        close(s.journal().back().delta, target.update.delta, 1e-11, "delta vs dense");
        close(s.materialize().values(), target.state.values(), 1e-11, "unrolled state");
      } else {
        require(s.journal().empty(), "boundary failed to reset journal");
        const auto boundary = Boundary::encode(target.state, 2, true);
        close(s.materialize().values(), boundary.materialize().values(), 1e-10, "boundary state");
      }
    }
  }
}
void codec() {
  const auto tied = Boundary::encode(Matrix(1, 5, {127, .5, 1.5, -2.5, -3.5}), 0, false);
  require(tied.codes() == std::vector<std::int8_t>{127, 0, 2, -2, -4}, "ties-to-even");
  const auto zero = Boundary::encode(Matrix(3, 2, Vector(6, 0)), 2, true);
  require(zero.materialize().values() == Vector(6, 0), "zero state");
  const double tiniest = std::numeric_limits<double>::denorm_min();
  const auto tiny = Boundary::encode(Matrix(1, 1, {tiniest}), 0, false);
  require(tiny.quant_scale() > 0 && tiny.materialize().values()[0] == tiniest, "subnormal scale");
  std::mt19937_64 rng(71);
  for (const auto& [rows, cols] : {std::pair<std::size_t, std::size_t>{7, 11}, {11, 7}, {128, 128}}) {
    auto values = randvec(rng, rows * cols);
    const auto a = randvec(rng, rows), b = randvec(rng, cols);
    Vector pure(rows * cols);
    for (std::size_t i = 0; i < rows; ++i)
      for (std::size_t j = 0; j < cols; ++j) {
        pure[i * cols + j] = a[i] * b[j] * 50;
        values[i * cols + j] += pure[i * cols + j];
      }
    close(Boundary::encode(Matrix(rows, cols, pure), 1, true).materialize().values(),
          pure, 1e-11, "known rank one");
    for (std::size_t rank : {0, 1, 2, 4})
      for (bool smooth : {false, true}) {
        const auto c = Boundary::encode(Matrix(rows, cols, values), rank, smooth);
        const auto decoded = c.materialize();
        const auto q = randvec(rng, rows);
        Vector expected(cols, 0);
        for (std::size_t i = 0; i < rows; ++i)
          for (std::size_t j = 0; j < cols; ++j) {
            const auto at = i * cols + j;
            const auto step = c.quant_scale() * c.row_scales()[i];
            require(c.codes()[at] >= -127, "reserved symmetric code");
            require(std::abs(values[at] - decoded.values()[at]) <=
                    .500001 * step + 1e-12 * (1 + std::abs(values[at])), "residual bound");
            expected[j] += decoded.values()[at] * q[i];
          }
        close(c.readout(q), expected, 1e-10, "packed matvec vs materialized");
      }
  }
}
void pending_and_restore() {
  std::mt19937_64 rng(999);
  Window committed(Matrix(8, 8, randvec(rng, 64)), {8, 1, true}, 100);
  for (std::size_t i = 0; i < 6; ++i) (void)committed.advance(input(rng, i, 8, 8));
  const auto snapshot = committed;
  auto direct = committed;
  Transaction tx(committed, 11);
  same(tx.keep(0), direct);
  std::vector<StepInput> steps;
  for (std::size_t i = 1; i <= 11; ++i) {
    steps.push_back(input(rng, i + 11, 8, 8));
    require(tx.advance(steps.back()) == direct.advance(steps.back()), "tentative output not exact");
    same(tx.keep(i), direct);
  }
  require(tx.keep(1).boundary_position() == 100, "rejected boundary leaked");
  require(tx.keep(2).boundary_position() == 108, "accepted boundary missing");
  require(tx.keep(10).boundary_position() == 116, "second boundary missing");
  same(committed, snapshot);
  for (std::size_t count = 0; count < steps.size(); ++count) {
    auto accepted = tx.keep(count);
    auto restored = snapshot;
    for (std::size_t i = 0; i < count; ++i) (void)restored.advance(steps[i]);
    require(accepted.advance(steps[count]) == restored.advance(steps[count]), "restore continuation");
    same(accepted, restored);
  }
  rejects<std::out_of_range>([&] { (void)tx.keep(12); }, "accepted pending overflow");
  rejects<std::length_error>([&] { (void)tx.advance(steps[0]); }, "pending capacity overflow");
  same(tx.keep(11), direct);
}
void validation() {
  rejects<std::invalid_argument>([] { Matrix(0, 1, {}); }, "zero dimension");
  rejects<std::invalid_argument>([] { Matrix(std::numeric_limits<std::size_t>::max(), 2, {}); },
                                 "size overflow");
  rejects<std::invalid_argument>([] { Boundary::encode(Matrix(1, 1, {0}), 2, true); }, "bad rank");
  rejects<std::domain_error>([] { Matrix(1, 1, {std::numeric_limits<double>::infinity()}); },
                             "non-finite matrix");
  const Matrix zero(1, 1, {0});
  rejects<std::invalid_argument>([&] { Window(zero, {0, 0, false}); }, "zero window");
  Window state(zero, {1, 0, false});
  const auto snapshot = state;
  rejects<std::invalid_argument>([&] { state.advance({1, 1, {}, {0}, {0}}); }, "bad shape");
  rejects<std::invalid_argument>([&] { state.advance({1.1, 1, {0}, {0}, {0}}); }, "bad decay");
  rejects<std::domain_error>([&] {
    state.advance({1, 1, {std::numeric_limits<double>::max()}, {2}, {0}});
  }, "boundary accepted an overflowing update");
  same(state, snapshot);
  Window edge(zero, {2, 0, false}, std::numeric_limits<std::uint64_t>::max() - 1);
  (void)edge.advance({1, 1, {1}, {1}, {1}});
  rejects<std::overflow_error>([&] { edge.advance({1, 1, {1}, {1}, {1}}); }, "position overflow");
  require(edge.position() == std::numeric_limits<std::uint64_t>::max(), "position corrupted");
  Transaction tx(snapshot, 2);
  rejects<std::domain_error>([&] { tx.advance({1, 1, {0}, {std::nan("")}, {1}}); }, "NaN accepted");
  require(tx.pending() == 0, "failed step changed frontier");
}
}  // namespace
int main() {
  try {
    recurrence(); codec(); pending_and_restore(); validation();
    std::cout << "LeapQuant CPU reference: 4 suites PASS\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
