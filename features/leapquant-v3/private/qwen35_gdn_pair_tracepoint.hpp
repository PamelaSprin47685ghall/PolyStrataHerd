#pragma once

#include "native_capture_endpoint.hpp"
#include <qwen35.hpp>

namespace herd::leapquant::sage::probe {
// Not installed or linked by production. Supply the original GDN trampoline
// from an exclusive private registrar, and run Engine::eval only via eval().
class Qwen35PairTracepoint final {
 public:
  using Qwen = strata::poly::Qwen35;
  using Block = Qwen::Block;
  using NativeGdn = void (*)(Qwen*, Block&, int);
  Qwen35PairTracepoint(Qwen&, std::size_t layer, std::uint64_t generation, NativeGdn);
  ~Qwen35PairTracepoint();
  Qwen35PairTracepoint(const Qwen35PairTracepoint&) = delete;
  Qwen35PairTracepoint& operator=(const Qwen35PairTracepoint&) = delete;
  void eval(const std::int32_t* ids, int count, bool logits);
  void gdn(Qwen*, Block&, int count);
  NativePair::View view() const { return endpoint_.view(); }
 private:
  void check_runtime() const;
  void enqueue(const Block&);
  void fence();
  Qwen& engine_;
  std::size_t layer_;
  NativeGdn original_;
  void* stream_;
  Endpoint endpoint_;
  int device_ = -1;
  float* buffer_ = nullptr;
  bool pending_ = false;
};
}
