#pragma once
#include "leapquant/window.hpp"
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace herd::leapquant::sage {
// One head of one native recurrent layer. Capture is host-visible and fenced by
// the caller; no device memory is accessed by this offline bridge.
struct Geometry { std::size_t dim, key_heads, value_heads; };

class HeadBridge {
 public:
  HeadBridge(Geometry g, std::size_t head, Settings settings)
      : g_{g}, head_{head}, settings_{settings} {
    if (g.dim == 0 || g.dim > 256 || g.dim % 32 || g.key_heads == 0 ||
        g.value_heads == 0 || g.value_heads > 256 ||
        g.value_heads % g.key_heads || head >= g.value_heads)
      throw std::invalid_argument("unsupported pinned Qwen35 GDN geometry");
  }
  std::size_t matrix_floats() const noexcept { return g_.value_heads * g_.dim * g_.dim; }
  std::size_t qkv_floats() const noexcept { return (2 * g_.key_heads + g_.value_heads) * g_.dim; }

  // Reset/capture requires a strictly new sequence generation. Native packed
  // matrix excludes the preceding convolution state; do not pass B.past.
  void capture(std::uint64_t generation, std::uint64_t pos,
               const float* native, std::size_t count) {
    if (generation <= generation_ || !native || count != matrix_floats() || pending_)
      throw std::invalid_argument("invalid fenced GDN capture");
    Vector transposed(g_.dim * g_.dim);
    for (std::size_t i=0; i<g_.dim; ++i)
      for (std::size_t j=0; j<g_.dim; ++j)
        transposed[i*g_.dim+j] = native[(head_*g_.dim+j)*g_.dim+i];
    Window next(Matrix(g_.dim,g_.dim,std::move(transposed)),settings_,pos);
    committed_ = std::move(next);
    generation_ = generation;
  }

  std::uint64_t begin(std::uint64_t generation, std::uint64_t pos, std::size_t count) {
    require_live(generation);
    if (pending_ || committed_->position() != pos || count == 0 || count > 128 ||
        count > std::numeric_limits<std::uint64_t>::max() - pos ||
        lease_ == std::numeric_limits<std::uint64_t>::max())
      throw std::invalid_argument("invalid GDN transaction");
    pending_.emplace(*committed_,count);
    return ++lease_;
  }

  // Input is a single GDN row AFTER the native norm/gate stages with scaled Q,
  // normalized K, raw V and already converted decay/share. Returns the
  // updated pre-output-norm head. Does not consume or mutate native tensors.
  Vector advance(std::uint64_t generation, std::uint64_t lease, std::uint64_t pos,
                 const float* qkv,
                 std::size_t nqkv, const float* decay, const float* share, std::size_t ngates) {
    require_live(generation);
    if (!pending_ || lease != lease_ || pos != committed_->position()+pending_->pending() || !qkv ||
        !decay || !share || nqkv != qkv_floats() || ngates != g_.value_heads)
      throw std::invalid_argument("invalid normalized GDN row");
    const auto d=g_.dim, keys=d*g_.key_heads, hk=head_%g_.key_heads;
    const auto vec=[&](std::size_t i) { return Vector(qkv+i,qkv+i+d); };
    return pending_->advance({decay[head_],share[head_],vec(keys+hk*d),
                              vec(2*keys+head_*d),vec(hk*d)});
  }

  // Reject a suffix or discard all with keep=0; the caller must independently
  // coordinate the native convolution and whole-layer/whole-engine publication.
  void finish(std::uint64_t generation, std::uint64_t lease, std::size_t keep) {
    require_live(generation);
    if (!pending_ || lease != lease_ || keep > pending_->pending())
      throw std::invalid_argument("invalid GDN accepted prefix");
    if (keep) committed_ = pending_->keep(keep);
    pending_.reset();
  }

  std::uint64_t position(std::uint64_t generation) const {
    require_live(generation);
    return committed_->position();
  }
  Vector readout(std::uint64_t generation, const Vector& query) const {
    require_live(generation);
    return committed_->readout(query);
  }

 private:
  void require_live(std::uint64_t generation) const {
    if (!committed_ || generation != generation_)
      throw std::invalid_argument("stale GDN generation");
  }
  Geometry g_;
  std::size_t head_;
  Settings settings_;
  std::uint64_t generation_=0, lease_=0;
  std::optional<Window> committed_;
  std::optional<Transaction> pending_;
};
}
