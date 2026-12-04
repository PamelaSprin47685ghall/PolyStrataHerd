#include "leapquant/gpu.hpp"
#if defined(LEAPQUANT_CUDA)
#include "../src/cuda_compat.hpp"
#endif
#include "leapquant/window.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace lq = herd::leapquant;
namespace gpu = herd::leapquant::gpu;
namespace {
void ck(hipError_t result, const char* step) {
  if (result != hipSuccess)
    throw std::runtime_error(std::string(step) + ": " + hipGetErrorString(result));
}
template <class T> class Device {
 public:
  explicit Device(std::size_t n) : n_(n) {
    if (n_) ck(hipMalloc(reinterpret_cast<void**>(&p_), n_ * sizeof(T)), "hipMalloc");
  }
  explicit Device(const std::vector<T>& data) : Device(data.size()) {
    if (n_) ck(hipMemcpy(p_, data.data(), n_ * sizeof(T), hipMemcpyHostToDevice), "upload");
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { if (p_) (void)hipFree(p_); }
  T* get() const { return p_; }
  std::vector<T> download() const {
    std::vector<T> out(n_);
    if (n_) ck(hipMemcpy(out.data(), p_, n_ * sizeof(T), hipMemcpyDeviceToHost), "download");
    return out;
  }
 private:
  std::size_t n_;
  T* p_ = nullptr;
};
std::vector<float> fp32(const lq::Vector& x) { return {x.begin(), x.end()}; }
void append(std::vector<float>& dst, const lq::Vector& x) {
  dst.insert(dst.end(), x.begin(), x.end());
}
void near(const std::vector<float>& got, const lq::Vector& expected) {
  if (got.size() != expected.size()) throw std::runtime_error("result shape");
  for (std::size_t i = 0; i < got.size(); ++i)
    if (!(std::abs(got[i] - expected[i]) <= 5e-5 * (1 + std::abs(expected[i]))))
      throw std::runtime_error("packed CPU and HIP differ at element " + std::to_string(i));
}
lq::Vector data(std::size_t n, int seed) {
  lq::Vector out(n);
  for (std::size_t i = 0; i < n; ++i)
    out[i] = std::sin(double(i + seed) * .13) * .1;
  return out;
}
void one_head(int rows, int cols, std::size_t rank, int count, bool zero_decay) {
  lq::Window state(lq::Matrix(rows, cols, data(rows * cols, 532)), {count + std::size_t{1}, rank, true});
  const auto q = data(rows, 77);
  for (int i = 0; i < count; ++i)
    (void)state.advance({zero_decay && i == count / 2 ? 0 : .987, .4,
                         data(rows, i), data(cols, i * 2), q});
  const auto& b = state.boundary();
  std::vector<float> l, r, a, k, u;
  for (const auto& f : b.left_factors()) append(l, f);
  for (const auto& f : b.right_factors()) append(r, f);
  for (const auto& step : state.journal()) {
    a.push_back(static_cast<float>(step.alpha));
    append(k, step.key);
    append(u, step.delta);
  }
  Device<std::int8_t> residual(b.codes());
  Device<float> scale(fp32(b.row_scales())), left(l), right(r), alpha(a), keys(k), delta(u), query(fp32(q));
  Device<float> output(cols), matrix(rows * cols);
  const gpu::View view{residual.get(), scale.get(), left.get(), right.get(), alpha.get(), keys.get(),
                       delta.get(), static_cast<float>(b.quant_scale()), rows, cols,
                       static_cast<int>(b.left_factors().size()), count};
  ck(gpu::readout(view, query.get(), output.get(), nullptr), "readout launch");
  ck(gpu::materialize(view, matrix.get(), nullptr), "materialize launch");
  ck(hipDeviceSynchronize(), "device synchronize");
  near(output.download(), state.readout(q));
  const auto dense = state.materialize();
  near(matrix.download(), dense.values());
  auto invalid = view;
  invalid.count = 65;
  if (gpu::readout(invalid, query.get(), output.get(), nullptr) != hipErrorInvalidValue)
    throw std::runtime_error("oversized journal accepted");
}
}  // namespace
int main() {
  try {
    int count = 0;
    const auto r = hipGetDeviceCount(&count);
    if (r == hipErrorNoDevice || (r == hipSuccess && count == 0)) return 77;
    ck(r, "hipGetDeviceCount");
    one_head(2, 3, 0, 0, false);
    one_head(128, 128, 2, 16, false);
    one_head(5, 129, 3, 64, true);
    std::cout << "LeapQuant GPU primitives match CPU inputs for 3 shapes\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
