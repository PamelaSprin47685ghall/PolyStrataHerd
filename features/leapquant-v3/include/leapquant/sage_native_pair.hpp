#pragma once

#include "leapquant/sage_gdn_bridge.hpp"
#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

namespace herd::leapquant::sage {

// One native Sage recurrent layer, serialized by the host caller. Both input
// planes must be host-visible and fenced after the SAME native token boundary.
// This object neither records a device event nor modifies device state.
class NativePair final {
 public:
  using Lease = std::uint64_t;
  struct Snapshot {
    std::uint64_t generation, position;
    std::size_t layer, past_floats;
    // Matches native save_layer: [three convolution-history rows][B.s].
    std::vector<float> packed;
  };
  using View = std::shared_ptr<const Snapshot>;

  NativePair(Geometry g, std::size_t layer) : layer_(layer) {
    // Validate before multiplying: each head count <= 256, dim <= 256.
    if (g.dim == 0 || g.dim > 256 || g.dim % 32 || g.key_heads == 0 ||
        g.value_heads == 0 || g.value_heads > 256 || g.key_heads > g.value_heads ||
        g.value_heads % g.key_heads || layer >= 40 || layer % 4 == 3)
      throw std::invalid_argument("unsupported Sage GDN paired state geometry");
    past_n_ = 3 * (2 * g.key_heads + g.value_heads) * g.dim;
    matrix_n_ = g.value_heads * g.dim * g.dim;
  }
  NativePair(const NativePair&) = delete;
  NativePair& operator=(const NativePair&) = delete;

  std::size_t past_floats() const noexcept { return past_n_; }
  std::size_t matrix_floats() const noexcept { return matrix_n_; }

  void reset(std::uint64_t generation, std::uint64_t position,
             const float* past, std::size_t np, const float* matrix, std::size_t nm) {
    if (generation == 0 || (committed_ && generation <= committed_->generation) || active_)
      throw std::invalid_argument("stale or busy paired reset");
    committed_ = capture(generation,position,past,np,matrix,nm);
  }

  Lease begin(std::uint64_t generation, std::uint64_t position, std::size_t count) {
    const auto c = view(generation);
    if (active_ || position != c->position || count == 0 || count > 128 ||
        count > std::numeric_limits<std::uint64_t>::max() - position ||
        serial_ == std::numeric_limits<Lease>::max())
      throw std::invalid_argument("invalid paired transaction");
    active_ = true;
    count_ = count;
    return ++serial_;
  }

  // Call after an independently authorized keep decision and the appropriate
  // native fence. Stage a single selected endpoint, never all trial states.
  void stage(std::uint64_t generation, Lease lease, std::uint64_t position,
             const float* past, std::size_t np, const float* matrix, std::size_t nm) {
    const auto c = require_active(generation,lease);
    if (staged_ || position <= c->position || position-c->position > count_)
      throw std::invalid_argument("invalid paired endpoint");
    staged_ = capture(generation,position,past,np,matrix,nm);
  }

  void finish(std::uint64_t generation, Lease lease, std::size_t keep) {
    const auto c = require_active(generation,lease);
    if (keep > count_ || (keep && (!staged_ || staged_->position-c->position != keep)))
      throw std::invalid_argument("paired snapshot does not match accepted prefix");
    if (keep) committed_ = std::move(staged_);
    staged_.reset();
    active_ = false;
  }

  View view(std::uint64_t generation) const {
    if (!committed_ || generation != committed_->generation)
      throw std::invalid_argument("stale paired generation");
    return committed_;
  }

  // Restores both portions to one exact native-layout host span. The caller
  // serializes destination access, and only a completed device copy (outside
  // this class) can make the restored span visible to the running engine.
  void restore(std::uint64_t generation, std::uint64_t position,
               float* packed, std::size_t count) const {
    const auto snap = view(generation);
    if (!packed || position != snap->position || count != snap->packed.size())
      throw std::invalid_argument("wrong paired restore destination");
    std::copy(snap->packed.begin(),snap->packed.end(),packed);
  }

 private:
  View require_active(std::uint64_t generation, Lease lease) const {
    auto c = view(generation);
    if (!active_ || lease != serial_)
      throw std::invalid_argument("stale paired lease");
    return c;
  }
  View capture(std::uint64_t generation, std::uint64_t position,
               const float* past, std::size_t np, const float* matrix, std::size_t nm) const {
    if (!past || !matrix || np != past_n_ || nm != matrix_n_)
      throw std::invalid_argument("invalid paired capture extent");
    Snapshot next{generation,position,layer_,past_n_,{}};
    next.packed.reserve(past_n_+matrix_n_);
    for (const auto& plane : {std::pair{past,np},std::pair{matrix,nm}})
      for (std::size_t i=0; i<plane.second; ++i) {
        const float value = plane.first[i];
        if (!std::isfinite(value))
          throw std::invalid_argument("nonfinite native paired state");
        next.packed.push_back(value);
      }
    return std::make_shared<const Snapshot>(std::move(next));
  }

  std::size_t layer_,past_n_=0,matrix_n_=0,count_=0;
  Lease serial_=0;
  bool active_=false;
  View committed_,staged_;
};
}
