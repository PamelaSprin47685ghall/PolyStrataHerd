#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace herd::leapquant {
using Vector = std::vector<double>;
class Matrix {
 public:
  Matrix(std::size_t rows, std::size_t cols, Vector row_major);
  std::size_t rows() const noexcept { return rows_; }
  std::size_t cols() const noexcept { return cols_; }
  const Vector& values() const noexcept { return values_; }
 private:
  std::size_t rows_, cols_;
  Vector values_;
};
struct Settings { std::size_t window = 16, rank = 2; bool smooth_rows = true; };
struct StepInput { double alpha, beta; Vector key, value, query; };
struct Update { double alpha; Vector key, delta; };
struct DenseStep { Matrix state; Update update; Vector output; };
DenseStep dense_step(const Matrix&, const StepInput&);

class Boundary {
 public:
  static Boundary encode(const Matrix&, std::size_t rank, bool smooth_rows);
  std::size_t rows() const noexcept { return rows_; }
  std::size_t cols() const noexcept { return cols_; }
  double quant_scale() const noexcept { return quant_scale_; }
  const Vector& row_scales() const noexcept { return row_scales_; }
  const std::vector<std::int8_t>& codes() const noexcept { return codes_; }
  const std::vector<Vector>& left_factors() const noexcept { return left_; }
  const std::vector<Vector>& right_factors() const noexcept { return right_; }
  Vector readout(const Vector&) const;
  Matrix materialize() const;
 private:
  Boundary() = default;
  std::size_t rows_ = 0, cols_ = 0;
  double quant_scale_ = 1;
  Vector row_scales_;
  std::vector<std::int8_t> codes_;
  std::vector<Vector> left_, right_;
};
class Window {
 public:
  Window(const Matrix&, Settings, std::uint64_t initial_position = 0);
  const Settings& settings() const noexcept { return settings_; }
  std::uint64_t boundary_position() const noexcept { return boundary_position_; }
  std::uint64_t position() const noexcept { return boundary_position_ + journal_.size(); }
  const Boundary& boundary() const noexcept { return *boundary_; }
  const std::vector<Update>& journal() const noexcept { return journal_; }
  Vector readout(const Vector&) const;
  Matrix materialize() const;
  // Return output from the updated state before boundary requantization.
  // Failures leave the supplied Window unchanged.
  Vector advance(const StepInput&);
 private:
  Settings settings_;
  std::uint64_t boundary_position_;
  std::shared_ptr<const Boundary> boundary_;
  std::vector<Update> journal_;
};
// In-memory reference transaction. The caller owns publication and synchronization.
class Transaction {
 public:
  Transaction(const Window&, std::size_t capacity);
  std::size_t pending() const noexcept { return versions_.size() - 1; }
  Vector advance(const StepInput&);
  Window keep(std::size_t accepted) const;
 private:
  std::size_t capacity_;
  std::vector<Window> versions_;
};
}  // namespace herd::leapquant
