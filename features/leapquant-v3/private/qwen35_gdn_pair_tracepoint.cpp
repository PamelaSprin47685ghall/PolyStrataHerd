#include "qwen35_gdn_pair_tracepoint.hpp"
#include <hip/hip_runtime.h>
#include <stdexcept>

namespace herd::leapquant::sage::probe {
namespace {
void check(hipError_t e) {
  if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
Geometry native_geometry(const Qwen35PairTracepoint::Qwen& q) {
  if (q.s_dim_ < 1 || q.k_heads_ < 1 || q.v_heads_ < 1)
    throw std::invalid_argument("missing native GDN geometry");
  return {static_cast<std::size_t>(q.s_dim_), static_cast<std::size_t>(q.k_heads_),
          static_cast<std::size_t>(q.v_heads_)};
}
}
Qwen35PairTracepoint::Qwen35PairTracepoint(Qwen& q, std::size_t layer,
                                         std::uint64_t generation, NativeGdn original)
    : engine_(q), layer_(layer), original_(original), stream_(q.st_),
      endpoint_(native_geometry(q), layer, generation) {
  if (!original || !stream_ || q.pos() != 0)
    throw std::invalid_argument("GDN probe needs native trampoline, live stream and pos=0");
  check(hipGetDevice(&device_));
  check_runtime();
  check(hipHostMalloc(&buffer_, endpoint_.floats() * sizeof(float)));
  try {
    enqueue(q.blocks_.at(layer_));
    fence();
    endpoint_.initialize(buffer_, endpoint_.floats());
  } catch (...) {
    if (!pending_ || hipStreamSynchronize(static_cast<hipStream_t>(stream_)) == hipSuccess)
      (void)hipHostFree(buffer_);
    // If DMA may still own the allocation, leave it live for private exit.
    throw;
  }
}
Qwen35PairTracepoint::~Qwen35PairTracepoint() {
  if (buffer_ && (!pending_ || hipStreamSynchronize(static_cast<hipStream_t>(stream_)) == hipSuccess))
    (void)hipHostFree(buffer_);
}
void Qwen35PairTracepoint::check_runtime() const {
  const auto& q = engine_;
  const auto& o = q.opt_;
  int dev = -1;
  check(hipGetDevice(&dev));
  const auto state_size = endpoint_.floats();
  if (dev != device_ || q.st_ != stream_ || !q.state_ || q.n_layer_ != 40 ||
      q.n_attn_ != 10 || q.n_gdn_ != 30 || q.blocks_.size() != 40 ||
      q.n_vocab() != 248320 || q.n_head_ != 16 || q.n_kv_ != 2 || q.head_dim_ != 256 ||
      q.total_experts() != 10240 || q.sequences() != 1 || q.max_context() != 128 ||
      q.max_rows() != 128 || q.pos() < 0 || q.pos() > 128 || q.rows_of_ ||
      q.rec_n_ != 30 * state_size || q.state_n_ < q.rec_n_ ||
      q.conv_dim_ <= 0 || static_cast<std::size_t>(q.conv_dim_) * 3 != endpoint_.past_floats() ||
      q.d_inner_ != q.v_heads_ * q.s_dim_ || q.next_ || q.split_ || q.draft_ ||
      q.recording_ || q.snap_bits_ || q.win_ || q.kv_ring() || !q.images_.empty() ||
      o.batch || o.graphs || o.draft || o.window != 1 || o.prompt_batch != 128)
    throw std::logic_error("unsupported effective Qwen35 GDN capture profile");
  hipStreamCaptureStatus status{};
  check(hipStreamIsCapturing(static_cast<hipStream_t>(stream_), &status));
  if (status != hipStreamCaptureStatusNone)
    throw std::logic_error("native GDN probe does not admit graph capture");
}
void Qwen35PairTracepoint::enqueue(const Block& block) {
  const auto stride = endpoint_.floats();
  const auto ordinal = layer_ - layer_ / 4;  // 3 GDN blocks per 4 layers.
  // rec_n_ extent and full unsplit layer layout were verified above.
  const auto* expected = engine_.state_ + ordinal * stride;
  if (pending_ || !block.gdn || block.past != expected ||
      block.s != expected + endpoint_.past_floats())
    throw std::logic_error("native GDN planes are not the pinned paired span");
  pending_ = true;
  check(hipMemcpyAsync(buffer_, expected, stride * sizeof(float),
                       hipMemcpyDeviceToHost, static_cast<hipStream_t>(stream_)));
}
void Qwen35PairTracepoint::fence() {
  check(hipStreamSynchronize(static_cast<hipStream_t>(stream_)));
  pending_ = false;
}
void Qwen35PairTracepoint::eval(const std::int32_t* ids, int n, bool logits) {
  try {
    check_runtime();
    if (!ids) throw std::invalid_argument("null GDN capture inputs");
    endpoint_.start(static_cast<std::uint64_t>(engine_.pos()), n);
    engine_.eval(ids, n, logits);
    check_runtime();
    endpoint_.publish(static_cast<std::uint64_t>(engine_.pos()), buffer_, endpoint_.floats(),
                      [&] { fence(); });
  } catch (...) {
    endpoint_.poison();
    throw;
  }
}
void Qwen35PairTracepoint::gdn(Qwen* q, Block& b, int n) {
  try {
    if (q != &engine_ || !b.gdn || q->pos() < 0 || q->st_ != stream_ ||
        q->rows_of_ || q->recording_ || q->snap_bits_ || q->win_)
      throw std::logic_error("foreign or speculative native GDN dispatch");
    std::size_t layer = 0;
    for (; layer < engine_.blocks_.size(); ++layer) {
      if (&b == &engine_.blocks_[layer]) break;
    }
    endpoint_.dispatch(layer, static_cast<std::uint64_t>(q->pos()), n,
                       [&] { original_(q, b, n); }, [&] { enqueue(b); });
  } catch (...) {
    endpoint_.poison();
    throw;
  }
}
}  // namespace herd::leapquant::sage::probe
