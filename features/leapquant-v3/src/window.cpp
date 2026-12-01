#include "leapquant/window.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace herd::leapquant {
namespace {
std::size_t area(std::size_t rows, std::size_t cols) {
  if (!rows || !cols || rows > std::numeric_limits<std::size_t>::max() / cols)
    throw std::invalid_argument("invalid LeapQuant matrix shape");
  return rows * cols;
}
void finite(double x) {
  if (!std::isfinite(x)) throw std::domain_error("non-finite LeapQuant arithmetic");
}
void check(const Vector& v, std::size_t n) {
  if (v.size() != n) throw std::invalid_argument("LeapQuant vector shape mismatch");
  for (double x : v) finite(x);
}
void check_step(const StepInput& t, std::size_t rows, std::size_t cols) {
  if (!(t.alpha >= 0 && t.alpha <= 1 && t.beta >= 0 && t.beta <= 1))
    throw std::invalid_argument("LeapQuant decay/gate outside [0,1]");
  check(t.key, rows);
  check(t.value, cols);
  check(t.query, rows);
}
bool nonzero(const Vector& v) {
  return std::any_of(v.begin(), v.end(), [](double x) { return x != 0; });
}
double dot(const Vector& a, const Vector& b) {
  const double v = std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
  finite(v);
  return v;
}
void add_scaled(Vector& dst, double f, const Vector& src) {
  if (f == 0) return;
  for (std::size_t i = 0; i < dst.size(); ++i) {
    dst[i] += f * src[i];
    finite(dst[i]);
  }
}
Vector matvec(const Matrix& s, const Vector& x) {
  Vector y(s.cols(), 0);
  for (std::size_t i = 0; i < s.rows(); ++i)
    for (std::size_t j = 0; j < s.cols(); ++j)
      y[j] += x[i] * s.values()[i * s.cols() + j];
  check(y, s.cols());
  return y;
}
void apply(Vector& out, std::size_t cols, const Update& u) {
  for (std::size_t i = 0; i < u.key.size(); ++i)
    for (std::size_t j = 0; j < cols; ++j) {
      auto& cell = out[i * cols + j];
      cell = u.alpha * cell + u.key[i] * u.delta[j];
      finite(cell);
    }
}
struct Factors { std::vector<Vector> left, right; };

// CPU reference: diagonalize the smaller normalized Gram matrix using cyclic
// Jacobi rotations and project the original matrix onto leading eigenvectors.
Factors factors_of(const Matrix& s, std::size_t rank) {
  Factors f;
  if (!rank) return f;
  double max_abs = 0;
  for (double x : s.values()) max_abs = std::max(max_abs, std::abs(x));
  if (!max_abs) return f;
  const bool left = s.rows() < s.cols();
  const auto n = left ? s.rows() : s.cols();
  const auto m = left ? s.cols() : s.rows();
  Vector gram(area(n, n), 0), eig(area(n, n), 0);
  const auto a = [&](std::size_t i, std::size_t j) {
    return s.values()[left ? i * s.cols() + j : j * s.cols() + i] / max_abs;
  };
  for (std::size_t p = 0; p < n; ++p) {
    eig[p * n + p] = 1;
    for (std::size_t q = p; q < n; ++q) {
      double g = 0;
      for (std::size_t k = 0; k < m; ++k) g += a(p, k) * a(q, k);
      gram[p * n + q] = gram[q * n + p] = g;
    }
  }
  const double eps = std::numeric_limits<double>::epsilon() * 16;
  bool converged = false;
  for (unsigned sweep = 0; sweep < 64 && !converged; ++sweep) {
    converged = true;
    for (std::size_t p = 0; p < n; ++p)
      for (std::size_t q = p + 1; q < n; ++q) {
        const double pp = gram[p * n + p], qq = gram[q * n + q], pq = gram[p * n + q];
        if (std::abs(pq) <= eps * std::max({1.0, std::abs(pp), std::abs(qq)})) continue;
        converged = false;
        const double tau = ((qq - pp) / 2) / pq;
        const double t = std::copysign(1 / (std::abs(tau) + std::hypot(1.0, tau)), tau);
        const double c = 1 / std::hypot(1.0, t), z = c * t;
        gram[p * n + p] = pp - t * pq;
        gram[q * n + q] = qq + t * pq;
        gram[p * n + q] = gram[q * n + p] = 0;
        for (std::size_t k = 0; k < n; ++k) {
          if (k != p && k != q) {
            const double kp = gram[k * n + p], kq = gram[k * n + q];
            gram[k * n + p] = gram[p * n + k] = c * kp - z * kq;
            gram[k * n + q] = gram[q * n + k] = z * kp + c * kq;
          }
          const double vp = eig[k * n + p], vq = eig[k * n + q];
          eig[k * n + p] = c * vp - z * vq;
          eig[k * n + q] = z * vp + c * vq;
        }
      }
  }
  if (!converged) throw std::domain_error("LeapQuant Jacobi convergence failed");
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](auto l, auto r) {
    return gram[l * n + l] > gram[r * n + r];
  });
  for (std::size_t i = 0; i < rank; ++i) {
    const auto p = order[i];
    if (gram[p * n + p] <= eps * std::max(1.0, gram[order.front() * n + order.front()]))
      break;
    Vector unit(n), weighted(m, 0);
    for (std::size_t k = 0; k < n; ++k) unit[k] = eig[k * n + p];
    for (std::size_t j = 0; j < m; ++j) {
      for (std::size_t k = 0; k < n; ++k) weighted[j] += unit[k] * a(k, j);
      weighted[j] *= max_abs;
      finite(weighted[j]);
    }
    if (left) {
      f.left.push_back(std::move(unit));
      f.right.push_back(std::move(weighted));
    } else {
      f.left.push_back(std::move(weighted));
      f.right.push_back(std::move(unit));
    }
  }
  return f;
}
std::int8_t quantize(double x) {
  const auto a = std::min(127.0, std::abs(x));
  const auto lo = static_cast<int>(std::floor(a));
  const auto frac = a - lo;
  const int magnitude = lo + (frac > .5 || (frac == .5 && lo % 2));
  return static_cast<std::int8_t>(std::signbit(x) ? -magnitude : magnitude);
}
}  // namespace
Matrix::Matrix(std::size_t rows, std::size_t cols, Vector data)
    : rows_(rows), cols_(cols), values_(std::move(data)) {
  check(values_, area(rows, cols));
}
DenseStep dense_step(const Matrix& s, const StepInput& t) {
  check_step(t, s.rows(), s.cols());
  auto k = t.key;
  for (double& x : k) x *= t.alpha;
  Vector delta(s.cols(), 0);
  if (t.beta != 0) {
    delta = matvec(s, k);
    for (std::size_t j = 0; j < delta.size(); ++j) delta[j] = t.beta * (t.value[j] - delta[j]);
    check(delta, s.cols());
  }
  Update u{t.alpha, t.key, std::move(delta)};
  auto values = s.values();
  apply(values, s.cols(), u);
  Matrix next(s.rows(), s.cols(), std::move(values));
  auto y = matvec(next, t.query);
  return {std::move(next), std::move(u), std::move(y)};
}
Boundary Boundary::encode(const Matrix& s, std::size_t rank, bool smooth) {
  if (rank > std::min(s.rows(), s.cols()))
    throw std::invalid_argument("LeapQuant rank exceeds matrix shape");
  Boundary b;
  b.rows_ = s.rows();
  b.cols_ = s.cols();
  auto f = factors_of(s, rank);
  b.left_ = std::move(f.left);
  b.right_ = std::move(f.right);
  b.row_scales_.assign(b.rows_, 1);
  auto residual = s.values();
  double max_abs = 0;
  for (std::size_t i = 0; i < b.rows_; ++i) {
    double norm = 0;
    for (std::size_t j = 0; j < b.cols_; ++j) {
      auto& r = residual[i * b.cols_ + j];
      for (std::size_t k = 0; k < b.left_.size(); ++k) r -= b.left_[k][i] * b.right_[k][j];
      finite(r);
      if (smooth) norm = std::hypot(norm, r);
    }
    finite(norm);
    if (smooth && norm > 0) b.row_scales_[i] = norm;
    for (std::size_t j = 0; j < b.cols_; ++j) {
      auto& r = residual[i * b.cols_ + j];
      r /= b.row_scales_[i];
      max_abs = std::max(max_abs, std::abs(r));
    }
  }
  if (max_abs) b.quant_scale_ = std::max(std::numeric_limits<double>::denorm_min(), max_abs / 127);
  b.codes_.reserve(residual.size());
  for (double x : residual) b.codes_.push_back(quantize(x / b.quant_scale_));
  (void)b.materialize(); // Reject a representation that cannot decode finitely.
  return b;
}
Matrix Boundary::materialize() const {
  Vector values(codes_.size());
  for (std::size_t i = 0; i < rows_; ++i)
    for (std::size_t j = 0; j < cols_; ++j) {
      const auto p = i * cols_ + j;
      auto y = (static_cast<double>(codes_[p]) * quant_scale_) * row_scales_[i];
      for (std::size_t k = 0; k < left_.size(); ++k) y += left_[k][i] * right_[k][j];
      values[p] = y;
    }
  return Matrix(rows_, cols_, std::move(values));
}
Vector Boundary::readout(const Vector& x) const {
  check(x, rows_);
  Vector y(cols_, 0);
  for (std::size_t i = 0; i < rows_; ++i) {
    if (x[i] == 0) continue;
    for (std::size_t j = 0; j < cols_; ++j)
      y[j] += x[i] * ((static_cast<double>(codes_[i * cols_ + j]) * quant_scale_) * row_scales_[i]);
  }
  check(y, cols_);
  for (std::size_t k = 0; k < left_.size(); ++k)
    if (nonzero(right_[k])) add_scaled(y, dot(left_[k], x), right_[k]);
  return y;
}
Window::Window(const Matrix& s, Settings settings, std::uint64_t pos)
    : settings_(settings), boundary_position_(pos) {
  if (!settings_.window) throw std::invalid_argument("LeapQuant window must be positive");
  boundary_ = std::make_shared<const Boundary>(Boundary::encode(s, settings_.rank, settings_.smooth_rows));
}
Vector Window::readout(const Vector& x) const {
  check(x, boundary_->rows());
  Vector y(boundary_->cols(), 0);
  if (!nonzero(x)) return y;
  double decay = 1;
  for (auto it = journal_.rbegin(); it != journal_.rend() && decay != 0; ++it) {
    if (nonzero(it->delta)) add_scaled(y, decay * dot(it->key, x), it->delta);
    decay *= it->alpha;
  }
  if (decay != 0) {
    Vector scaled = x;
    for (double& v : scaled) v *= decay;
    add_scaled(y, 1, boundary_->readout(scaled));
  }
  return y;
}
Matrix Window::materialize() const {
  const auto base = boundary_->materialize();
  auto values = base.values();
  for (const auto& u : journal_) apply(values, base.cols(), u);
  return Matrix(base.rows(), base.cols(), std::move(values));
}
Vector Window::advance(const StepInput& t) {
  const auto rows = boundary_->rows(), cols = boundary_->cols();
  check_step(t, rows, cols);
  if (position() == std::numeric_limits<std::uint64_t>::max())
    throw std::overflow_error("LeapQuant position overflow");
  Vector delta(cols, 0);
  if (t.beta != 0) {
    Vector k = t.key;
    for (double& x : k) x *= t.alpha;
    delta = readout(k);
    for (std::size_t j = 0; j < cols; ++j) delta[j] = t.beta * (t.value[j] - delta[j]);
    check(delta, cols);
  }
  auto q = t.query;
  for (double& x : q) x *= t.alpha;
  auto output = readout(q);
  if (nonzero(delta)) add_scaled(output, dot(t.key, t.query), delta);
  Update u{t.alpha, t.key, std::move(delta)};
  if (journal_.size() + 1 == settings_.window) {
    auto values = materialize().values();
    apply(values, cols, u);
    auto next = std::make_shared<const Boundary>(Boundary::encode(
        Matrix(rows, cols, std::move(values)), settings_.rank, settings_.smooth_rows));
    boundary_position_ = position() + 1;
    boundary_ = std::move(next);
    journal_.clear();
  } else {
    journal_.push_back(std::move(u));
  }
  return output;
}
Transaction::Transaction(const Window& committed, std::size_t capacity)
    : capacity_(capacity), versions_{committed} {}
Vector Transaction::advance(const StepInput& t) {
  if (pending() >= capacity_) throw std::length_error("LeapQuant pending capacity exceeded");
  auto prepared = versions_.back();
  auto output = prepared.advance(t);
  versions_.push_back(std::move(prepared));
  return output;
}
Window Transaction::keep(std::size_t n) const {
  if (n > pending()) throw std::out_of_range("LeapQuant accepted prefix out of range");
  return versions_[n];
}
}  // namespace herd::leapquant
