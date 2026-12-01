#pragma once

#include "leapquant/sage_native_pair.hpp"

namespace herd::leapquant::sage::probe {
// Driver-owned, serialized, fatal on any disagreement. The caller provides
// a dedicated host buffer and fences all native work before publish.
class Endpoint final {
 public:
  Endpoint(Geometry geometry, std::size_t layer, std::uint64_t generation)
      : pair_(geometry, layer), worker_layer_(layer), generation_(generation) {
    if (!generation_) throw std::invalid_argument("invalid native capture generation");
  }
  void initialize(const float* packed, std::size_t count) {
    if (initialized_ || invalid_ || !packed || count != floats())
      invalidate("wrong initial native capture");
    try {
      pair_.reset(generation_, 0, packed, pair_.past_floats(),
                  packed + pair_.past_floats(), pair_.matrix_floats());
    } catch (...) {
      poison();
      throw;
    }
    initialized_ = true;
  }
  void start(std::uint64_t at, int count) {
    if (invalid_ || active_ || !initialized_ || count < 1 || count > 128 ||
        at > 128 || static_cast<unsigned>(count) > 128 - at)
      invalidate("bad native capture eval admission");
    try {
      lease_ = pair_.begin(generation_, at, static_cast<std::size_t>(count));
    } catch (...) {
      poison();
      throw;
    }
    at_ = at;
    count_ = count;
    active_ = true;
    seen_ = false;
    ordinal_ = 0;
  }
  template<class Original, class Enqueue>
  void dispatch(std::size_t layer, std::uint64_t at, int count,
                Original original, Enqueue enqueue) {
    if (invalid_ || !active_ || at != at_ || count != count_ ||
        ordinal_ >= 30 || layer != ordinal_ + ordinal_ / 3)
      invalidate("unexpected native GDN dispatch");
    try {
      original();
      if (layer == worker_layer_) {
        enqueue();
        seen_ = true;
      }
      ++ordinal_;
    } catch (...) {
      poison();
      throw;
    }
  }
  template<class Fence>
  void publish(std::uint64_t actual_end, const float* packed,
               std::size_t count, Fence fence) {
    if (invalid_ || !active_ || !seen_ || ordinal_ != 30 || !packed || count != floats() ||
        actual_end != at_ + static_cast<unsigned>(count_))
      invalidate("native GDN endpoint is incomplete");
    try {
      fence();
      pair_.stage(generation_, lease_, actual_end,
                  packed, pair_.past_floats(),
                  packed + pair_.past_floats(), pair_.matrix_floats());
      pair_.finish(generation_, lease_, static_cast<std::size_t>(count_));
      active_ = false;
    } catch (...) {
      poison();
      throw;
    }
  }
  NativePair::View view() const {
    if (invalid_ || !initialized_)
      throw std::logic_error("native GDN probe is not usable");
    return pair_.view(generation_);
  }
  // Retain a shared snapshot acquired before failure for audit only.
  void poison() noexcept { invalid_ = true; }
  std::size_t floats() const noexcept { return pair_.past_floats() + pair_.matrix_floats(); }
  std::size_t past_floats() const noexcept { return pair_.past_floats(); }
 private:
  [[noreturn]] void invalidate(const char* why) {
    poison();
    throw std::logic_error(why);
  }
  NativePair pair_;
  std::size_t worker_layer_, ordinal_ = 0;
  std::uint64_t generation_, at_ = 0;
  NativePair::Lease lease_ = 0;
  int count_ = 0;
  bool initialized_ = false, active_ = false, seen_ = false, invalid_ = false;
};
}  // namespace herd::leapquant::sage::probe
