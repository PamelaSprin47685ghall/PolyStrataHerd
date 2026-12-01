#include "qwen35_stage1_tracepoint.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <stdexcept>
namespace herd::bfla_v2::stage1 {
namespace {
void check(hipError_t err) {
    if (err != hipSuccess) throw std::runtime_error(hipGetErrorString(err));
}
}
Qwen35Tracepoint::Qwen35Tracepoint(Qwen& q, int experts, NativeAttention a, NativeStore s)
    : engine_(q), experts_(experts), native_attend_(a), native_store_(s),
      shadow_(&q, 8160, 32), stream_(q.st_) {
    if (!a || !s || !stream_ || q.pos() != 0) throw std::invalid_argument("BFLA Stage1 missing original trampolines/stream");
    check(hipGetDevice(&device_));
    check_runtime();
    check(hipHostMalloc(&capture_, Shadow::max_eval_rows * Shadow::key_width * sizeof(float)));
}
Qwen35Tracepoint::~Qwen35Tracepoint() {
    // On a failed fence do not release storage that a queued D2H might
    // still use. The single-purpose process must exit after invalidation.
    if (capture_ && (!capture_pending_ ||
        hipStreamSynchronize(static_cast<hipStream_t>(stream_)) == hipSuccess)) (void)hipHostFree(capture_);
}
void Qwen35Tracepoint::check_runtime() {
    int current = -1;
    check(hipGetDevice(&current));
    const auto& q = engine_;
    const auto& o = q.opt_;
    if (invalid_ || current != device_ || q.st_ != stream_ || q.n_head_ != 16 || q.n_kv_ != 2 ||
        q.head_dim_ != 256 || q.n_layer_ != 40 || q.n_vocab() != 248320 || q.max_context() != Shadow::cap ||
        q.max_rows() != Shadow::max_eval_rows || q.n_attn_ != 10 || q.n_gdn_ != 30 ||
        q.row_bytes() != 10880 || q.total_experts() != 10240 || experts_ < 1 ||
        q.cached_experts() != experts_ || q.expert_cap_ != experts_ || !q.freeze_experts_ ||
        q.sequences() != 1 || q.split_ || q.next_ || q.draft_ || q.recording_ || q.rows_of_ ||
        q.fattn_ || q.fdec_ || !q.images_.empty() || q.kv_ring() || o.kv_grow || o.kv_resident ||
        o.kv_format != strata::poly::KvFmt::kQ8_0 || o.batch || o.graphs || o.draft || o.window != 1 ||
        o.prompt_batch != Shadow::max_eval_rows || o.expert_swaps || o.cpu_share != 0)
        throw std::logic_error("BFLA Stage1 unsupported native effective profile");
    hipStreamCaptureStatus status{};
    check(hipStreamIsCapturing(static_cast<hipStream_t>(stream_), &status));
    if (status != hipStreamCaptureStatusNone) throw std::logic_error("BFLA Stage1 graph capture unsupported");
}
void Qwen35Tracepoint::eval(Phase phase, const std::int32_t* tokens, int n, bool logits) {
    try {
        check_runtime();
        if (!tokens || engine_.pos() < 0 || engine_.pos() > Shadow::cap)
            throw std::logic_error("BFLA Stage1 invalid native position or input");
        const auto receipt = shadow_.eval(&engine_, phase, static_cast<int>(engine_.pos()), n,
            [&] { engine_.eval(tokens, n, logits); },
            [&] {
                // Native non-logit eval advances position without a final
                // fence. End receipts certify device completion as well.
                check(hipStreamSynchronize(static_cast<hipStream_t>(stream_)));
                check_runtime();
                return engine_.pos();
            });
        for (int i = 0; i < Shadow::layers; ++i)
            std::fprintf(stderr, "BFLA_STAGE1 phase=%s layer=%d pos=%d rows=%d experts=%d completed_blocks=%zu\n",
                phase == Phase::prompt ? "prompt" : "forced", 3 + 4*i, receipt.pos, receipt.count, experts_,
                receipt.full_blocks[i]);
    } catch (...) {
        invalid_ = true;
        throw;
    }
}
void Qwen35Tracepoint::attend(Qwen* q, Block& b, int layer, std::int64_t pos, int n) {
    if (q != &engine_ || layer < 3 || layer > 39 || layer % 4 != 3 ||
        &b != &engine_.blocks_.at(static_cast<std::size_t>(layer)) || b.gdn)
        throw std::logic_error("BFLA Stage1 unexpected native attention layer");
    shadow_.attend(q, &b, layer, pos, n, [&] { native_attend_(q, b, layer, pos, n); });
}
void Qwen35Tracepoint::store(Qwen* q, Block& b, std::int64_t pos, int n) {
    if (q != &engine_ || !q->k_) throw std::logic_error("BFLA Stage1 missing native store scratch");
    shadow_.store(q, &b, pos, n, [&] { native_store_(q, b, pos, n); },
        [&](float* dst, std::size_t count) {
            const auto stream = static_cast<hipStream_t>(stream_);
            capture_pending_ = true;
            check(hipMemcpyAsync(capture_, q->k_, count * sizeof(float), hipMemcpyDeviceToHost, stream));
            check(hipStreamSynchronize(stream));
            capture_pending_ = false;
            std::copy_n(capture_, count, dst);
        });
}
}  // namespace herd::bfla_v2::stage1
