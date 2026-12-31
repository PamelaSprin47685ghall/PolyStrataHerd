#include <herd/module.hpp>
#include <herd/patch.hpp>
#include <herd/env.hpp>
#include "herd_kv/p1_admission.hpp"
#include "shadow.hpp"
#include "attention_shadow.hpp"
#include "owner_store.hpp"
#include "native_q8_reader.hpp"
#include "dense_q8_key.hpp"
#include "resident_replay.hpp"
#include "effective_profile.hpp"
#include <strata/poly/kernels.hpp>
#include <algorithm>
#include <array>
#include <qwen35.hpp>
#include <runtime.hpp>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>

extern "C" void herd_p1_logits_driver() __attribute__((weak));

namespace {
using namespace strata::poly;
using herd::kv::P1Admission;
using herd::kv::P1Profile;
constexpr char module[] = "kv-p1-trace";
P1Profile cli_profile{};
bool cli_accepted = false;
bool shadow_enabled = false, shadow_prefill = false, shadow_decode = false;
std::int64_t shadow_prompt_rows = 0;
bool attention_shadow = false, attended_prefill = false, attended_decode = false;
thread_local int native_attention_layer = -1;
constexpr int witness_layer = 3;
constexpr int sage_layers = 40, attention_layers = 10;
using OwnerStore = herd::kv::p1::SawOwnerStore;
struct GateSnapshot {
    static constexpr auto per_route = OwnerStore::max_rows * OwnerStore::query_width;
    float* data = nullptr;
    explicit GateSnapshot(bool three_routes = false) {
        if (hipHostMalloc(&data,(three_routes ? 3 : 2)*per_route*sizeof(float)) != hipSuccess)
            throw std::runtime_error("kv-p1: cannot allocate pre-gate snapshot");
    }
    ~GateSnapshot() { if (data) (void)hipHostFree(data); }
    GateSnapshot(const GateSnapshot&) = delete;
    GateSnapshot& operator=(const GateSnapshot&) = delete;
};
struct NativeFineStage {
    using Status = herd::saw::gpu::Status;
    static constexpr auto status_count = OwnerStore::max_rows * OwnerStore::kv_heads;
    std::uint16_t* keys = nullptr;
    Status *status = nullptr, *host = nullptr;
    NativeFineStage() {
        const auto status_bytes = status_count*sizeof(Status);
        if (hipMalloc(&keys,OwnerStore::max_rows*OwnerStore::kv_width*sizeof(*keys)) != hipSuccess ||
            hipMalloc(&status,status_bytes) != hipSuccess || hipHostMalloc(&host,status_bytes) != hipSuccess) {
            release();
            throw std::runtime_error("kv-p1: cannot allocate native fine-K stage");
        }
    }
    ~NativeFineStage() { release(); }
    NativeFineStage(const NativeFineStage&) = delete;
    NativeFineStage& operator=(const NativeFineStage&) = delete;
private:
    void release() noexcept {
        if (host) (void)hipHostFree(host);
        if (status) (void)hipFree(status);
        if (keys) (void)hipFree(keys);
    }
};
struct Owner {
    Qwen35* engine = nullptr;
    bool rotate_values = false, q8_values = false, fine_keys = false, q8_keys = false, compare_tensors = false, native_fine = false;
    bool compare_dense_keys = false;
    using Layers = std::array<OwnerStore,attention_layers>;
    Layers layers;
    std::unique_ptr<Layers> dense_fine_layers;
    std::unique_ptr<GateSnapshot> gate;
    std::unique_ptr<NativeFineStage> fine_stage;
};
std::unique_ptr<Owner> owner;
bool quality_driver = false;
constexpr std::size_t prefix_cap = 128, kv_width = 2 * 256, q_width = 16 * 256;
struct Capture {
    float* data = nullptr;
    std::size_t rows = 0;
    Capture() {
        void* buffer = nullptr;
        if (hipHostMalloc(&buffer,(2 * prefix_cap * kv_width + q_width) * sizeof(float)) != hipSuccess)
            throw std::runtime_error("kv-p1-trace: pinned attention capture allocation failed");
        data = static_cast<float*>(buffer);
    }
    ~Capture() { if (data) (void)hipHostFree(data); }
    Capture(const Capture&) = delete;
    Capture& operator=(const Capture&) = delete;
    float* key() const { return data; }
    float* value() const { return data + prefix_cap * kv_width; }
    float* query() const { return data + 2 * prefix_cap * kv_width; }
};
std::unique_ptr<Capture> attention_capture;
using Open = std::unique_ptr<Engine> (*)(const Options&);
void* originals[7]{};
enum Hook { open_id, alloc_id, store_id, attend_id, block_id, rows_id, window_id };
std::atomic_uint64_t opens{}, allocs{}, store_one{}, store_many{}, attn_one{}, attn_many{};

bool only_module() {
    const char* value = herd::env_raw("HERD_MODULES");
    return value && std::strcmp(value, module) == 0;
}

// Pin an exact logical prefill/decode boundary. Offline generation may
// process the final prompt token alone to produce its first logits. A
// single-row store is not itself proof that generation has started.
std::int64_t inline_prompt_rows(int argc, char** argv) {
    for (int i=1; i+1<argc; ++i) {
        if (std::string_view(argv[i]) != "--tokens") continue;
        std::string_view ids(argv[i+1]);
        std::int64_t count = 0;
        for (;;) {
            const auto comma = ids.find(',');
            int id = 0;
            if (!herd::kv::p1_detail::uint_arg(ids.substr(0, comma),id) || ++count > 8192) return 0;
            if (comma == std::string_view::npos) return count;
            ids.remove_prefix(comma+1);
        }
    }
    return 0;
}

int dimension(const Shards& model, const char* key) {
    const auto* item = model.get(key);
    if (!item || !item->is_num() || item->u > static_cast<unsigned>(std::numeric_limits<int>::max())) return 0;
    return static_cast<int>(item->u);
}

std::unique_ptr<Engine> open_engine(const Options& options) {
    if (!cli_accepted || opens.load(std::memory_order_relaxed) != 0)
        throw std::runtime_error("kv-p1-trace requires one first-party CLI open");
    auto p = cli_profile;
    p.native_q8 = options.kv_format == KvFmt::kQ8_0;
    p.kv_resident = options.kv_resident;
    p.batch = options.batch;
    p.graphs = options.graphs;
    p.draft = options.draft;
    p.window = options.window;
    p.batch_mtp = options.batch_mtp;
    p.external_draft = !options.draft_model.empty();
    p.layer_split = !options.layer_split.empty() || options.expert_gpu >= 0;
    {
        const Shards meta(options.model);
        const auto* arch = meta.get("general.architecture");
        p.architecture = arch ? std::string_view(arch->s) : std::string_view{};
        p.hip = true;
        if (quality_driver && dimension(meta,"qwen35moe.block_count") != sage_layers)
            throw std::runtime_error("kv-p1 logits requires the 40-layer Sage architecture");
        p.query_heads = dimension(meta,"qwen35moe.attention.head_count");
        p.kv_heads = dimension(meta,"qwen35moe.attention.head_count_kv");
        p.head_dim = dimension(meta,"qwen35moe.attention.key_length");
        if (dimension(meta,"qwen35moe.attention.value_length") != p.head_dim)
            throw std::runtime_error("kv-p1-trace mismatched K/V dimensions");
        const auto admission = herd::kv::admit_p1_trace(module, p);
        if (admission != P1Admission::accepted)
            throw std::runtime_error(herd::kv::p1_admission_reason(admission).data());
    }
    auto engine = reinterpret_cast<Open>(originals[open_id])(options);
    auto* qwen = dynamic_cast<Qwen35*>(engine.get());
    if (!qwen)
        throw std::runtime_error("kv-p1-trace effective engine is not Qwen35");
    if (quality_driver) {
        if (qwen->n_layer_ != sage_layers || qwen->n_vocab() != 248320 || qwen->draft_ ||
            qwen->kv_ring() || qwen->fattn_ || qwen->fdec_ || !qwen->images_.empty() ||
            qwen->opt_.max_context != static_cast<int>(OwnerStore::max_rows))
            throw std::runtime_error("kv-p1 logits: unsupported effective Sage profile");
        for (int i=0; i<sage_layers; ++i)
            if (!qwen->runs(i) || qwen->blocks_.at(i).gdn == (i%4 == 3))
                throw std::runtime_error("kv-p1 logits: unexpected Sage layer layout");
    }
    if (owner) owner->engine = qwen;
    ++opens;
    return engine;
}

void alloc(Qwen35* e) {
    reinterpret_cast<void(*)(Qwen35*)>(originals[alloc_id])(e);
    ++allocs;
}
void capture_attention(Qwen35* e,std::int64_t pos,int n) {
    if (!attention_shadow || attended_decode || native_attention_layer != witness_layer) return;
    if (pos < 0 || n < 1 || n > static_cast<int>(prefix_cap) ||
        e->recording_ || e->rows_of_ || e->n_head_ != 16 || e->n_kv_ != 2 || e->head_dim_ != 256 ||
        !e->st_ || e->fattn_ || e->fdec_ || e->kv_ring() > 0)
        throw std::runtime_error("kv-p1-trace: unexpected native attention capture dispatch");
    if (!attention_capture) attention_capture = std::make_unique<Capture>();
    auto& capture = *attention_capture;
    if (static_cast<std::uint64_t>(pos) != capture.rows ||
        static_cast<std::size_t>(n) > prefix_cap - capture.rows)
        throw std::runtime_error("kv-p1-trace: attention prefix gap or cap exceeded");
    const auto next = capture.rows + static_cast<std::size_t>(n);
    const bool prefill = !attended_prefill && n > 1 && next <= static_cast<std::size_t>(shadow_prompt_rows);
    const bool decode = attended_prefill && n == 1 && pos == shadow_prompt_rows;
    const auto stream = static_cast<hipStream_t>(e->st_);
    const auto bytes = static_cast<std::size_t>(n) * kv_width * sizeof(float);
    const auto offset = capture.rows * kv_width;
    auto status = hipMemcpyAsync(capture.key()+offset,e->k_,bytes,hipMemcpyDeviceToHost,stream);
    if (status == hipSuccess)
        status = hipMemcpyAsync(capture.value()+offset,e->v_,bytes,hipMemcpyDeviceToHost,stream);
    if (status == hipSuccess && (prefill || decode))
        status = hipMemcpyAsync(capture.query(),e->q_+static_cast<std::size_t>(n-1)*q_width,
                                q_width*sizeof(float),hipMemcpyDeviceToHost,stream);
    const auto fence = hipStreamSynchronize(stream);
    if (status != hipSuccess || fence != hipSuccess)
        throw std::runtime_error("kv-p1-trace: same-stream attention snapshot failed");
    capture.rows = next;
    if (!prefill && !decode) return;
    const auto result = herd::kv::p1::verify_saw_attention_shadow(
        capture.key(),capture.value(),next,capture.query(),stream);
    const char* backend = n >= kStageRows ? "staged-attend-batch" : "short-attend";
    std::fprintf(stderr,"[kv-attention] phase=%s backend=%s layer=%d n=%d query_pos=%zu prefix=%zu heads=%zu channels=%zu scales=%zu codes=%zu bad_rows=%zu bad_heads=%zu tolerance_failures=%zu codec_max=%.9g codec_rms=%.9g gpu_max=%.9g gpu_rms=%.9g\n",
        prefill ? "prefill" : "decode",backend,witness_layer,n,next-1,next,
        result.compared_heads,result.compared_channels,result.scale_mismatches,result.code_mismatches,
        result.gpu_row_failures,result.gpu_head_failures,result.gpu_tolerance_failures,
        result.codec_max_abs,result.codec_rms,result.gpu_max_abs,result.gpu_rms);
    if (result.code != herd::kv::p1::SawAttentionCode::ok) {
        std::fprintf(stderr,"[kv-attention] status=%d hip=%d\n",
            static_cast<int>(result.code),static_cast<int>(result.hip_error));
        throw std::runtime_error("kv-p1-trace: SAW attention comparison failed");
    }
    if (prefill) attended_prefill = true;
    if (decode) attended_decode = true;
}

void store(Qwen35* e,Qwen35::Block& b,std::int64_t pos,int n) {
    if (owner)
        throw std::runtime_error("kv-p1 owner refuses a native cache write");
    reinterpret_cast<void(*)(Qwen35*,Qwen35::Block&,std::int64_t,int)>(originals[store_id])(e,b,pos,n);
    ++(n == 1 ? store_one : store_many);
    capture_attention(e,pos,n);
    if (!shadow_enabled || (shadow_prefill && shadow_decode)) return;
    const bool prefill = !shadow_prefill && n > 1 && pos >= 0 && pos <= shadow_prompt_rows-2;
    const bool decode = shadow_prefill && !shadow_decode && n == 1 && pos == shadow_prompt_rows;
    if (!prefill && !decode) return;
    if (pos < 0 || e->recording_ || e->rows_of_ || e->n_kv_ != 2 || !e->st_)
        throw std::runtime_error("kv-p1-trace: shadow capture requires resident, unrecorded single-sequence K/V");
    // Native store has enqueued the producers on this same stream. Shadow
    // consumes the scratch here, before the next phase can enqueue reuse.
    const auto result = herd::kv::p1::verify_saw_shadow(e->k_, e->v_,
        static_cast<std::size_t>(n), static_cast<std::size_t>(e->n_kv_),
        static_cast<hipStream_t>(e->st_));
    std::fprintf(stderr,"[kv-shadow] phase=%s pos=%lld head_rows=%zu scales=%zu codes=%zu decoded=%zu failures=%zu fp64_scales=%zu fp64_codes=%zu\n",
        prefill ? "prefill" : "decode",static_cast<long long>(pos),result.sampled_head_rows,
        result.scale_mismatches,result.code_mismatches,result.decode_mismatches,result.gpu_row_failures,
        result.fp64_scale_mismatches,result.fp64_code_mismatches);
    if (result.code != herd::kv::p1::SawShadowCode::ok) {
        std::fprintf(stderr,"[kv-shadow] status=%d hip=%d\n",
            static_cast<int>(result.code),static_cast<int>(result.hip_error));
        throw std::runtime_error("kv-p1-trace: SAW shadow encoding/decoding comparison failed");
    }
    if (prefill) shadow_prefill = true;
    else { shadow_decode = true; }
}
hipError_t write_pinned_q8_rows(const float* values,std::int8_t* codes,std::uint16_t* scales,
                                 std::size_t start,std::size_t count,hipStream_t stream) noexcept {
    try {
        store_q8(values,codes,scales,static_cast<int>(OwnerStore::kv_width),static_cast<int64_t>(start),
                 static_cast<int>(count),stream,OwnerStore::kv_width);
        return hipGetLastError();
    } catch (...) {
        return hipErrorInvalidValue;
    }
}

// If a launch or native adapter rejects after a host copy was queued,
// retire that copy before unwinding/releasing pinned host and stage memory.
struct SnapshotFence {
    hipStream_t stream;
    bool pending = true;
    ~SnapshotFence() { if (pending) (void)hipStreamSynchronize(stream); }
};
void snapshot_pre_gate(float* dest,const float* source,std::size_t elements,hipStream_t stream) {
    if (hipMemcpyAsync(dest,source,elements*sizeof(float),hipMemcpyDeviceToHost,stream) != hipSuccess)
        throw std::runtime_error("kv-p1: pre-gate device snapshot copy failed");
}
struct NativeTensorStats {
    std::size_t same = 0;
    double maximum = 0, rms = 0;
};
NativeTensorStats pre_gate_stats(const float* a,const float* b,std::size_t elements) {
    NativeTensorStats stats;
    double square = 0;
    for (std::size_t i=0; i<elements; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
            throw std::runtime_error("kv-p1: nonfinite pre-gate output");
        const double d = static_cast<double>(a[i])-b[i];
        square += d*d;
        stats.maximum = std::max(stats.maximum,std::abs(d));
        stats.same += std::memcmp(a+i,b+i,sizeof(float)) == 0;
    }
    stats.rms = std::sqrt(square/static_cast<double>(elements));
    return stats;
}
herd::kv::p1::NativeSageQ8Scratch native_sage_scratch(Qwen35* e) {
    return {e->score_,e->awork_,reinterpret_cast<std::uint16_t*>(e->q8w_),e->work_halves_,
            e->blas_,e->chunk_,e->opt_.max_context};
}

void compare_native_pre_gate(Qwen35* e,const OwnerStore::PreparedAppend& cache,int layer,int64_t pos,int n,hipStream_t stream) {
    using namespace herd::kv::p1;
    const auto exact = cache.exact_q8_view();
    if (!exact.key_codes || exact.rows != static_cast<std::size_t>(pos+n))
        throw std::runtime_error("kv-p1: invalid exact Q8 snapshot binding");
    if (!owner->gate) owner->gate = std::make_unique<GateSnapshot>();
    auto& host = *owner->gate;
    const auto els = static_cast<std::size_t>(n) * OwnerStore::query_width;
    SnapshotFence snapshot_fence{stream};
    snapshot_pre_gate(host.data,e->att_,els,stream);
    // Stream ordering prevents this second route from overwriting the first
    // snapshot. The native result, not the diagnostic, drives the model.
    const auto route = attend_native_sage_q8_external(e->q_,
        NativeSageQ8Cache{exact.key_codes,exact.key_scales,exact.value_codes,exact.value_scales,exact.rows},
        pos,n,native_sage_scratch(e),e->att_,stream);
    auto* const native = host.data+GateSnapshot::per_route;
    snapshot_pre_gate(native,e->att_,els,stream);
    if (hipStreamSynchronize(stream) != hipSuccess)
        throw std::runtime_error("kv-p1: pre-gate device snapshot fence failed");
    snapshot_fence.pending = false;
    const auto stats = pre_gate_stats(host.data,native,els);
    std::fprintf(stderr,"P1_TENSOR_NATIVE layer=%d pos=%lld rows=%d route=%s elements=%zu same=%zu max=%.9g rms=%.9g\n",
        layer,static_cast<long long>(pos),n,route == NativeSageQ8Route::staged_attend_batch ? "staged" : "short",
        els,stats.same,stats.maximum,stats.rms);
}

void materialize_fine_keys(const OwnerStore::FineKeyQ8View& view,NativeFineStage& stage,hipStream_t stream) {
    namespace gpu = herd::saw::gpu;
    auto error = hipSuccess;
    for (std::size_t h=0; h<OwnerStore::kv_heads && error==hipSuccess; ++h)
        error = gpu::decode_fine_key_g64_native_f16(view.keys[h],0,view.rows,
            stage.keys+h*OwnerStore::channels,OwnerStore::kv_width,
            stage.status+h*OwnerStore::max_rows,stream);
    for (std::size_t h=0; h<OwnerStore::kv_heads && error==hipSuccess; ++h) {
        const auto offset = h*OwnerStore::max_rows;
        error=hipMemcpyAsync(stage.host+offset,stage.status+offset,view.rows*sizeof(*stage.host),
                             hipMemcpyDeviceToHost,stream);
    }
    const auto sync = hipStreamSynchronize(stream);
    if (error!=hipSuccess || sync!=hipSuccess)
        throw std::runtime_error("kv-p1: native fine-K decode failed to complete");
    for (std::size_t h=0; h<OwnerStore::kv_heads; ++h) {
        const auto* status = stage.host+h*OwnerStore::max_rows;
        if (!std::all_of(status,status+view.rows,[](auto x){return x==gpu::Status::ok;}))
            throw std::runtime_error("kv-p1: invalid decoded fine K row");
    }
}

void read_fine_via_native(Qwen35* e,const OwnerStore::PreparedAppend& cache,int layer,int64_t pos,int n,hipStream_t stream) {
    using namespace herd::kv::p1;
    const auto view = cache.fine_key_q8_view();
    if (!view.value_codes || view.rows != static_cast<std::size_t>(pos+n))
        throw std::runtime_error("kv-p1: invalid fine K / Q8 V binding");
    if (!owner->fine_stage) owner->fine_stage = std::make_unique<NativeFineStage>();
    auto& stage = *owner->fine_stage;
    materialize_fine_keys(view,stage,stream);
    const auto route = attend_native_sage_f16k_q8v_external(e->q_,
        NativeSageF16KQ8VCache{stage.keys,view.value_codes,view.value_scales,view.rows},pos,n,
        native_sage_scratch(e),e->att_,stream);
    std::fprintf(stderr,"P1_NATIVE_FINE layer=%d pos=%lld rows=%d route=%s\n",layer,
        static_cast<long long>(pos),n,route == NativeSageQ8Route::staged_attend_batch ? "staged" : "short");
}

void compare_dense_pre_gate(Qwen35* e,const OwnerStore::PreparedAppend& primary,const OwnerStore::PreparedAppend& fine,int layer,
                            int64_t pos,int n,hipStream_t stream) {
    namespace gpu = herd::saw::gpu;
    using namespace herd::kv::p1;
    const auto exact = primary.exact_q8_view();
    const auto alternate = fine.fine_key_q8_view();
    const auto prefix = static_cast<std::size_t>(pos+n);
    if (!exact.key_codes || !exact.key_scales || !exact.value_codes || !exact.value_scales ||
        exact.rows != prefix || alternate.rows != prefix)
        throw std::runtime_error("kv-p1: invalid dense-K prefix binding");
    if (!owner->fine_stage) owner->fine_stage = std::make_unique<NativeFineStage>();
    if (!owner->gate) owner->gate = std::make_unique<GateSnapshot>(true);
    auto& stage = *owner->fine_stage;
    const auto els = static_cast<std::size_t>(n) * OwnerStore::query_width;
    auto* const dense_q8 = owner->gate->data;
    auto* const dense_g64 = dense_q8+GateSnapshot::per_route;
    auto* const packed = dense_g64+GateSnapshot::per_route;
    SnapshotFence snapshot_fence{stream};

    // Only K changes between these native reads. G64's secondary store
    // validates its own cache, but neither comparison consumes its V.
    const auto dense_read = [&] {
        return attend_native_sage_f16k_q8v_external(e->q_,
            NativeSageF16KQ8VCache{stage.keys,exact.value_codes,exact.value_scales,prefix},
            pos,n,native_sage_scratch(e),e->att_,stream);
    };
    auto error = decode_native_q8_key_dense_f16(exact.key_codes,exact.key_scales,exact.rows,
                                               0,prefix,stage.keys,stage.status,stream);
    if (error == hipSuccess)
        error = hipMemcpyAsync(stage.host,stage.status,prefix*sizeof(*stage.host),hipMemcpyDeviceToHost,stream);
    const auto completion = hipStreamSynchronize(stream);
    if (error != hipSuccess || completion != hipSuccess)
        throw std::runtime_error("kv-p1: native dense Q8 key decode failed to complete");
    if (!std::all_of(stage.host,stage.host+prefix,[](auto x){return x == gpu::Status::ok;}))
        throw std::runtime_error("kv-p1: invalid dense Q8 key row");
    const auto q8_route = dense_read();
    snapshot_pre_gate(dense_q8,e->att_,els,stream);

    // Both native readers fence before borrowing the same stage again.
    materialize_fine_keys(alternate,stage,stream);
    const auto g64_route = dense_read();
    snapshot_pre_gate(dense_g64,e->att_,els,stream);

    // Keep packed native Q8 output in att_. The two dense outputs never
    // drive the model; its whole trajectory is replayable against control.
    const auto packed_route = attend_native_sage_q8_external(e->q_,
        NativeSageQ8Cache{exact.key_codes,exact.key_scales,exact.value_codes,exact.value_scales,exact.rows},
        pos,n,native_sage_scratch(e),e->att_,stream);
    snapshot_pre_gate(packed,e->att_,els,stream);
    if (hipStreamSynchronize(stream) != hipSuccess)
        throw std::runtime_error("kv-p1: dense-K snapshot fence failed");
    snapshot_fence.pending = false;
    const auto expected = n >= kStageRows ? NativeSageQ8Route::staged_attend_batch : NativeSageQ8Route::short_attend;
    if (q8_route != expected || g64_route != expected || packed_route != expected)
        throw std::runtime_error("kv-p1: dense-K tensor routes differ");
    const auto native = pre_gate_stats(packed,dense_q8,els);
    const auto key = pre_gate_stats(dense_q8,dense_g64,els);
    std::fprintf(stderr,"P1_TENSOR_DENSE_K layer=%d pos=%lld rows=%d route=%s elements=%zu native_same=%zu native_max=%.9g native_rms=%.9g key_same=%zu key_max=%.9g key_rms=%.9g\n",
        layer,static_cast<long long>(pos),n,expected == NativeSageQ8Route::staged_attend_batch ? "staged" : "short",
        els,native.same,native.maximum,native.rms,key.same,key.maximum,key.rms);
}

// Pinned Qwen35::attn and attn_store projection/normalization and output gate
// are preserved. Only their cache transport and the attention read change.
void owner_attend(Qwen35* e,Qwen35::Block& b,int layer,std::int64_t pos,int n) {
    if (owner->engine != e || layer < 0 || layer >= sage_layers || layer%4 != 3 ||
        &b != &e->blocks_.at(layer) || b.gdn || e->recording_ || e->rows_of_ ||
        !e->images_.empty() || e->kv_ring() || !e->st_ || n < 1 || pos < 0 ||
        pos > static_cast<std::int64_t>(OwnerStore::max_rows) ||
        static_cast<std::size_t>(n) > OwnerStore::max_rows - static_cast<std::size_t>(pos))
        throw std::runtime_error("kv-p1 owner: unexpected attention dispatch");
    auto& cache = owner->layers.at(static_cast<std::size_t>(layer/4));
    if (cache.rows() != static_cast<std::size_t>(pos))
        throw std::runtime_error("kv-p1 owner: nonconsecutive cache rows");
    int64_t first;
    const auto* axes = e->turns(pos,n,&first);
    e->lin(b.wq,e->xn_,e->qg_,n,e->xq_);
    head_norm_rope(e->qg_,2*e->head_dim_,fp(b.q_norm),e->q_,e->head_dim_,
        e->n_head_,e->n_rot_,e->theta_scale_,first,n,e->rms_eps_,e->st_,nullptr,axes,e->sections_,nullptr);
    e->lin_pair(b.wk,b.wv,e->xn_,e->kraw_,e->v_,n,e->xq_);
    head_norm_rope(e->kraw_,e->head_dim_,fp(b.k_norm),e->k_,e->head_dim_,
        e->n_kv_,e->n_rot_,e->theta_scale_,first,n,e->rms_eps_,e->st_,nullptr,axes,e->sections_,nullptr);
    const auto stream = static_cast<hipStream_t>(e->st_);
    const auto start = static_cast<std::size_t>(pos), count = static_cast<std::size_t>(n);
    OwnerStore::PreparedAppend append(cache);
    const auto result = owner->q8_keys
        ? append.prepare<true,false,true>(start,count,e->k_,e->v_,e->q_,e->att_,stream,false,&write_pinned_q8_rows)
        : owner->fine_keys
        ? append.prepare<true,true>(start,count,e->k_,e->v_,e->q_,e->att_,stream,false,&write_pinned_q8_rows)
        : owner->q8_values
            ? append.prepare<true>(start,count,e->k_,e->v_,e->q_,e->att_,stream,false,&write_pinned_q8_rows)
            : append.prepare(start,count,e->k_,e->v_,e->q_,e->att_,stream,owner->rotate_values);
    if (result != hipSuccess)
        throw std::runtime_error(std::string("kv-p1 owner: SAW append/read failed: ") + hipGetErrorString(result));
    std::optional<OwnerStore::PreparedAppend> secondary;
    if (owner->compare_dense_keys) {
        auto& fine = owner->dense_fine_layers->at(static_cast<std::size_t>(layer/4));
        if (fine.rows() != start)
            throw std::runtime_error("kv-p1: dense-K diagnostic prefix not consecutive");
        auto& pending = secondary.emplace(fine);
        const auto check = pending.prepare<true,true>(
            start,count,e->k_,e->v_,e->q_,e->att_,stream,false,&write_pinned_q8_rows);
        if (check != hipSuccess)
            throw std::runtime_error(std::string("kv-p1: secondary G64 append failed: ") + hipGetErrorString(check));
        compare_dense_pre_gate(e,append,pending,layer,pos,n,stream);
    }
    if (owner->native_fine) read_fine_via_native(e,append,layer,pos,n,stream);
    if (owner->compare_tensors) compare_native_pre_gate(e,append,layer,pos,n,stream);
    mul_sigmoid(e->att_,e->qg_+e->head_dim_,e->head_dim_,n*e->n_head_,2*e->head_dim_,false,e->st_);
    e->lin(b.wo,e->att_,e->ao_,n);
    const auto launch = hipPeekAtLastError();
    if (launch != hipSuccess)
        throw std::runtime_error(std::string("kv-p1 owner: gate/projection launch failed: ") + hipGetErrorString(launch));
    // Every selected reader has fenced before this point; the remaining
    // gate/projection work does not reference private cache bytes. This is
    // per-layer publication, not recovery if a later model layer fails.
    if (append.commit(secondary ? &*secondary : nullptr) != hipSuccess)
        throw std::logic_error("kv-p1 owner: missing prepared append at publication");
    std::fprintf(stderr,"P1_OWNER_WRITE layer=%d pos=%lld rows=%d\n",layer,static_cast<long long>(pos),n);
    std::fprintf(stderr,"P1_OWNER_READ layer=%d pos=%lld rows=%d\n",layer,static_cast<long long>(pos),n);
}

void attend(Qwen35* e,Qwen35::Block& b,int layer,std::int64_t pos,int n) {
    if (owner) {
        owner_attend(e,b,layer,pos,n);
        ++(n == 1 ? attn_one : attn_many);
        return;
    }
    const struct RestoreLayer {
        int previous;
        ~RestoreLayer() { native_attention_layer = previous; }
    } reset_layer{native_attention_layer};
    native_attention_layer = layer;
    reinterpret_cast<void(*)(Qwen35*,Qwen35::Block&,int,std::int64_t,int)>(originals[attend_id])(e,b,layer,pos,n);
    ++(n == 1 ? attn_one : attn_many);
}
void block(Qwen35*,Qwen35::Block&,int,std::int64_t,int) {
    throw std::runtime_error("kv-p1-trace refuses unexpected attention block pass");
}
void rows(Qwen35*,Qwen35::Block&,int,int) {
    throw std::runtime_error("kv-p1-trace refuses unexpected batched attention rows");
}
void window(Engine*,const int32_t*,int) {
    throw std::runtime_error("kv-p1-trace refuses unexpected speculative window");
}

int register_seams() {
    if (!only_module()) {
        std::fprintf(stderr,"[kv-p1] select exactly HERD_MODULES=kv-p1-trace; no other cache owner allowed\n");
        return -1;
    }
    struct Entry { const char* name; const char* symbol; void* replacement; };
    const Entry entries[] = {
        {"kv-p1.open","_ZN6strata4poly6Engine4openERKNS0_7OptionsE",herd::raw(&open_engine)},
        {"kv-p1.alloc","_ZN6strata4poly6Qwen3512alloc_cachesEv",herd::raw(&alloc)},
        {"kv-p1.store","_ZN6strata4poly6Qwen3510attn_storeERNS1_5BlockEli",herd::raw(&store)},
        {"kv-p1.attend","_ZN6strata4poly6Qwen354attnERNS1_5BlockEili",herd::raw(&attend)},
        {"kv-p1.block","_ZN6strata4poly6Qwen3515attn_block_passERNS1_5BlockEili",herd::raw(&block)},
        {"kv-p1.rows","_ZN6strata4poly6Qwen359attn_rowsERNS1_5BlockEii",herd::raw(&rows)},
        {"kv-p1.window","_ZN6strata4poly6Engine6windowEPKii",herd::raw(&window)},
    };
    void* resolved[std::size(entries)]{};
    for (std::size_t i=0; i<std::size(entries); ++i) {
        resolved[i] = herd::resolve(entries[i].symbol);
        if (!resolved[i]) {
            std::fprintf(stderr,"[kv-p1] unresolved target: %s\n",entries[i].symbol);
            return -1;
        }
    }
    for (std::size_t i=0; i<std::size(entries); ++i)
        if (!herd::add_for(module,entries[i].name,resolved[i],entries[i].replacement,&originals[i],nullptr))
            return -1;
    return static_cast<int>(std::size(entries));
}
}

HERD_MODULE(kv_p1_trace,module,"Private native attention call counters",nullptr,false,nullptr,register_seams,nullptr)

extern "C" int __real_main(int, char**);
namespace herd::kv::p1 {
namespace {
Qwen35* resident_engine = nullptr;
hipStream_t resident_stream = nullptr;
int resident_device = -1;

void replay_hip_check(hipError_t error, const char* operation) {
    if (error != hipSuccess)
        throw std::runtime_error(std::string("kv-p1 resident ") + operation + ": " + hipGetErrorString(error));
}
}

void attest_effective_profile(Engine& engine, int experts) {
    auto* q = dynamic_cast<Qwen35*>(&engine);
    if (!quality_driver || !q || opens.load() != 1 ||
        (owner && owner->engine != q))
        throw std::runtime_error("kv-p1 pinned profile: missing dedicated engine/owner binding");
    int device = -1;
    replay_hip_check(hipGetDevice(&device),"query pinned device");
    if (device != q->device_)
        throw std::runtime_error("kv-p1 pinned profile: current device differs from engine");

    const auto route = !owner ? OwnerRoute::native_q8
        : owner->native_fine ? OwnerRoute::g64_native_reader
        : owner->compare_dense_keys ? OwnerRoute::dense_k_tensor
        : owner->compare_tensors ? OwnerRoute::q8_tensor
        : owner->q8_keys ? OwnerRoute::q8_owner
        : owner->fine_keys ? OwnerRoute::g64_q8_v
        : owner->q8_values ? OwnerRoute::saw_s4_q8_v
        : owner->rotate_values ? OwnerRoute::saw_s4_rotated_v : OwnerRoute::saw_s4;
    const auto& o = q->opt_;
#if defined(STRATA_USE_HIP)
    constexpr bool hip = true;
#else
    constexpr bool hip = false;
#endif
    const EffectiveProfile actual{
        hip, q->st_ != nullptr, device, q->pos(), q->max_context(), q->max_rows(),
        o.prompt_batch, o.batch, q->sequences(), o.graphs, o.draft, q->drafts(),
        q->split_ || q->next_ || q->recording_ || q->rows_of_ || q->fattn_ || q->fdec_ ||
          !q->images_.empty() || !o.draft_model.empty() || o.cpu_share!=0,
        q->max_window(), q->kv_format()==static_cast<int>(KvFmt::kQ8_0), o.kv_grow,
        o.kv_resident, q->kv_ring(), q->n_vocab(), q->cached_experts(), q->total_experts(),
        q->expert_cap_, q->freeze_experts_, o.expert_swaps, route};
    if (const auto mismatch = effective_mismatch(actual,experts); !mismatch.empty())
        throw std::runtime_error("kv-p1 pinned profile: unexpected effective " + std::string(mismatch));
    if (o.window != actual.window || q->n_head_!=16 || q->n_kv_!=2 || q->head_dim_!=256 ||
        q->n_attn_!=10 || q->n_gdn_!=30)
        throw std::runtime_error("kv-p1 pinned profile: unexpected effective geometry/window");

    // Upstream separately prints the placement FNV when the experts are
    // loaded. Do not regenerate or label a requested value as that evidence.
    const auto jbool = [](bool x) { return x ? "true" : "false"; };
    const int n = std::fprintf(stderr,
        "%s {\"schema\":\"%s\",\"backend\":\"hip\",\"device\":%d,\"pos\":%lld,"
        "\"max_context\":%d,\"max_rows\":%d,\"prompt_batch\":%d,\"batch\":%d,\"sequences\":%d,"
        "\"graphs\":%s,\"draft\":%s,\"draft_active\":%s,\"window\":%d,\"kv_format\":\"q8_0\","
        "\"kv_grow\":%s,\"kv_resident\":%d,\"kv_ring\":%d,\"vocab\":%d,"
        "\"gpu_experts\":%d,\"total_experts\":%d,\"experts_frozen\":%s,\"expert_swaps\":%d,"
        "\"owner\":\"%s\",\"owner_profile\":\"%s\"}\n",
        effective_marker.data(), effective_schema.data(), actual.device,
        static_cast<long long>(actual.pos), actual.max_context, actual.max_rows,
        actual.prompt_batch, actual.batch, actual.sequences,
        jbool(actual.graphs), jbool(actual.draft), jbool(actual.draft_active), actual.window,
        jbool(actual.kv_grow), actual.kv_resident, actual.kv_ring, actual.vocab, actual.gpu_experts,
        actual.total_experts, jbool(actual.experts_frozen), actual.expert_swaps,
        owner ? "saw" : "native-q8", owner_profile(actual.route).data());
    if (n < 0 || std::fflush(stderr))
        throw std::runtime_error("kv-p1 pinned profile: failed to write effective receipt");
}

void attest_pinned_experts(Engine& engine, int experts) {
    auto* q = dynamic_cast<Qwen35*>(&engine);
    if (experts<1 || experts>sage_experts || !q || q->cached_experts()!=experts ||
        q->expert_cap_!=experts || !q->freeze_experts_ || q->opt_.expert_swaps)
        throw std::runtime_error("kv-p1 pinned profile: effective expert placement changed");
}

void resident_check(Engine& engine, std::int64_t expected) {
    auto* qwen = dynamic_cast<Qwen35*>(&engine);
    if (!quality_driver || !qwen || opens.load() != 1 || qwen->pos() != expected ||
        expected < 0 || expected > static_cast<std::int64_t>(OwnerStore::max_rows) ||
        qwen->split_ || qwen->next_ || qwen->draft_ || qwen->recording_ || qwen->rows_of_ ||
        !qwen->images_.empty() || qwen->kv_ring() || qwen->opt_.batch || qwen->opt_.graphs ||
        qwen->expert_cap_ < 1 || qwen->expert_cap_ > 10240 || !qwen->freeze_experts_ ||
        qwen->opt_.expert_swaps || !qwen->st_ || (owner && owner->engine != qwen))
        throw std::runtime_error("kv-p1 resident engine/position invariant");
    auto stream = static_cast<hipStream_t>(qwen->st_);
    int device = -1;
    replay_hip_check(hipGetDevice(&device),"query device");
    if (device != qwen->device_ ||
        (resident_engine && (resident_engine != qwen || resident_stream != stream || resident_device != device)))
        throw std::runtime_error("kv-p1 resident changed engine, stream or device");
    if (!resident_engine) {
        if (expected != 0) throw std::runtime_error("kv-p1 resident must start at zero");
        resident_engine = qwen;
        resident_stream = stream;
        resident_device = device;
    }
    replay_hip_check(hipStreamSynchronize(stream),"fence compute");
    // Retire any auxiliary stream work in this process before destroying
    // owner storage or starting a new sequence on the same engine.
    replay_hip_check(hipDeviceSynchronize(),"fence device");
    const auto check_layers = [expected](const Owner::Layers& layers) {
        if (!std::all_of(layers.begin(),layers.end(),[expected](const OwnerStore& layer){
                return layer.rows() == static_cast<std::size_t>(expected);
            }))
            throw std::runtime_error("kv-p1 resident owner layer position invariant");
    };
    if (owner) {
        check_layers(owner->layers);
        if (owner->dense_fine_layers) check_layers(*owner->dense_fine_layers);
    }
}

void resident_reset(Engine& engine, std::int64_t previous) {
    if (previous <= 0) throw std::runtime_error("kv-p1 resident refuses empty prior case");
    resident_check(engine,previous);
    std::unique_ptr<Owner> fresh;
    if (owner) {
        fresh = std::make_unique<Owner>();
        fresh->engine = resident_engine;
        fresh->rotate_values = owner->rotate_values;
        fresh->q8_values = owner->q8_values;
        fresh->fine_keys = owner->fine_keys;
        fresh->q8_keys = owner->q8_keys;
        fresh->compare_tensors = owner->compare_tensors;
        fresh->native_fine = owner->native_fine;
        fresh->compare_dense_keys = owner->compare_dense_keys;
        if (fresh->compare_dense_keys)
            fresh->dense_fine_layers = std::make_unique<Owner::Layers>();
    }
    // No old owner survives the boundary; never reuse a failed cache.
    owner = std::move(fresh);
    engine.reset();
    resident_check(engine,0);
}

void resident_finish(Engine& engine) noexcept {
    // On errors the process aborts its replay; just retire enqueued work
    // and release owner allocations while the engine is still alive.
    if (quality_driver && (!resident_engine || resident_engine == &engine)) {
        if (resident_stream) (void)hipStreamSynchronize(resident_stream);
        (void)hipDeviceSynchronize();
        owner.reset();
        resident_engine = nullptr;
        resident_stream = nullptr;
        resident_device = -1;
    }
}
}

extern "C" int __wrap_main(int argc,char** argv) {
    quality_driver = herd_p1_logits_driver != nullptr;
    const char* owner_flag = herd::env_raw("HERD_KV_P1_OWNER");
    if (owner_flag && std::strcmp(owner_flag,"0") != 0 && std::strcmp(owner_flag,"1") != 0) {
        std::fprintf(stderr,"[kv-p1] HERD_KV_P1_OWNER must be 0 or 1\n");
        return 2;
    }
    const bool use_owner = owner_flag && std::strcmp(owner_flag,"1") == 0;
    if ((quality_driver || use_owner) && (!only_module() || !quality_driver)) {
        std::fprintf(stderr,"[kv-p1] owner/quality requires dedicated logits driver and sole trace module\n");
        return 2;
    }
    const char* rotation = herd::env_raw("HERD_KV_P1_ROTATE_V");
    if (rotation && (!use_owner ||
        (std::strcmp(rotation,"0") != 0 && std::strcmp(rotation,"1") != 0))) {
        std::fprintf(stderr,"[kv-p1] HERD_KV_P1_ROTATE_V must be 0 or 1 with the SAW owner active\n");
        return 2;
    }
    const char* q8_value = herd::env_raw("HERD_KV_P1_Q8_V");
    if (q8_value && (!use_owner || rotation || std::strcmp(q8_value,"1") != 0)) {
        std::fprintf(stderr,"[kv-p1] HERD_KV_P1_Q8_V=1 requires the SAW owner without V rotation\n");
        return 2;
    }
    const char* fine_key = herd::env_raw("HERD_KV_P1_FINE_K");
    if (fine_key && (!q8_value || std::strcmp(fine_key,"g64") != 0)) {
        std::fprintf(stderr,"[kv-p1] HERD_KV_P1_FINE_K=g64 requires Q8 V ablation\n");
        return 2;
    }
    const char* q8_keys = herd::env_raw("HERD_KV_P1_Q8_K");
    if (q8_keys && (!q8_value || fine_key || std::strcmp(q8_keys,"1") != 0)) {
        std::fprintf(stderr,"[kv-p1] HERD_KV_P1_Q8_K=1 requires Q8 V and no fine key layout\n");
        return 2;
    }
    const char* tensor_flag = herd::env_raw("HERD_KV_P1_Q8_TENSOR");
    if (tensor_flag && (!q8_keys || std::strcmp(tensor_flag,"1") != 0)) {
        std::fprintf(stderr,"[kv-p1] HERD_KV_P1_Q8_TENSOR=1 requires the exact Q8 K/V owner\n");
        return 2;
    }
    const char* native_fine = herd::env_raw("HERD_KV_P1_NATIVE_FINE");
    if (native_fine && (!fine_key || std::strcmp(native_fine,"1") != 0)) {
        std::fprintf(stderr,"[kv-p1] native fine K requires the G64 K / Q8 V profile\n");
        return 2;
    }
    const char* dense_k_flag = herd::env_raw("HERD_KV_P1_DENSE_K_TENSOR");
    if (dense_k_flag && (!q8_keys || tensor_flag || native_fine ||
                        std::strcmp(dense_k_flag,"1") != 0)) {
        std::fprintf(stderr,"[kv-p1] HERD_KV_P1_DENSE_K_TENSOR=1 requires exact Q8 K/V without another route\n");
        return 2;
    }
    const char* shadow_flag = herd::env_raw("HERD_KV_P1_SHADOW");
    if (shadow_flag && std::strcmp(shadow_flag,"0") != 0 && std::strcmp(shadow_flag,"1") != 0) {
        std::fprintf(stderr,"[kv-p1] HERD_KV_P1_SHADOW must be 0 or 1\n");
        return 2;
    }
    shadow_enabled = shadow_flag && std::strcmp(shadow_flag,"1") == 0;
    const char* attention_flag = herd::env_raw("HERD_KV_P1_ATTENTION");
    if (attention_flag && std::strcmp(attention_flag,"0") != 0 && std::strcmp(attention_flag,"1") != 0) {
        std::fprintf(stderr,"[kv-p1] HERD_KV_P1_ATTENTION must be 0 or 1\n");
        return 2;
    }
    attention_shadow = attention_flag && std::strcmp(attention_flag,"1") == 0;
    if (attention_shadow && !shadow_enabled) {
        std::fprintf(stderr,"[kv-p1] attention capture requires codec shadow enabled\n");
        return 2;
    }
    if (quality_driver && shadow_enabled) {
        std::fprintf(stderr,"[kv-p1] logits driver and shadows cannot be combined\n");
        return 2;
    }
    if (!only_module()) {
        if (shadow_enabled) {
            std::fprintf(stderr,"[kv-p1] shadow requires the explicit sole trace owner\n");
            return 2;
        }
        return __real_main(argc,argv);
    }
    if (!herd::is_module_active(module)) {
        std::fprintf(stderr,"[kv-p1] selected trace is not active\n");
        return 2;
    }
    if (quality_driver) {
        // Fixed options in this separately linked driver; the hook still
        // verifies the actual Options and model before opening the engine.
        cli_profile.text_only = cli_profile.offline_tokens = true;
        cli_profile.lookup = 0;
        cli_accepted = true;
        if (use_owner) {
            owner = std::make_unique<Owner>();
            owner->rotate_values = rotation && std::strcmp(rotation,"1") == 0;
            owner->q8_values = q8_value != nullptr;
            owner->fine_keys = fine_key != nullptr;
            owner->q8_keys = q8_keys != nullptr;
            owner->compare_tensors = tensor_flag != nullptr;
            owner->native_fine = native_fine != nullptr;
            owner->compare_dense_keys = dense_k_flag != nullptr;
            if (owner->compare_dense_keys)
                owner->dense_fine_layers = std::make_unique<Owner::Layers>();
            if (owner->native_fine) std::fprintf(stderr,"P1_SAW_PROFILE q8_v=1 k_group=64 native_f16k=1\n");
            else if (owner->compare_tensors) std::fprintf(stderr,"P1_SAW_PROFILE q8_kv=1 native_tensor=1\n");
            else if (owner->compare_dense_keys) std::fprintf(stderr,"P1_SAW_PROFILE q8_kv=1 dense_k_tensor=1\n");
            else if (owner->q8_keys) std::fprintf(stderr,"P1_SAW_PROFILE q8_kv=1\n");
            else if (owner->fine_keys) std::fprintf(stderr,"P1_SAW_PROFILE q8_v=1 k_group=64\n");
            else if (owner->q8_values) std::fprintf(stderr,"P1_SAW_PROFILE q8_v=1\n");
            else std::fprintf(stderr,"P1_SAW_PROFILE rotate_v=%d\n",int(owner->rotate_values));
        }
        const int code = __real_main(argc,argv);
        owner.reset();
        return code;
    }
    const auto admission = herd::kv::inspect_p1_cli(argc,argv,cli_profile);
    if (admission != P1Admission::accepted) {
        std::fprintf(stderr,"[kv-p1] admission rejected: %s\n",herd::kv::p1_admission_reason(admission).data());
        return 2;
    }
    if (shadow_enabled) {
        shadow_prompt_rows = inline_prompt_rows(argc,argv);
        if (shadow_prompt_rows < 2) {
            std::fprintf(stderr,"[kv-p1] shadow requires 2..8192 inline text token IDs\n");
            return 2;
        }
    }
    if (attention_shadow && shadow_prompt_rows >= static_cast<std::int64_t>(prefix_cap)) {
        std::fprintf(stderr,"[kv-p1] attention shadow needs fewer than 128 prompt rows\n");
        return 2;
    }
    cli_accepted = true;
    const int code = __real_main(argc,argv);
    attention_capture.reset();
    if (code == 0 && attention_shadow && !(attended_prefill && attended_decode)) {
        std::fprintf(stderr,"[kv-p1] attention shadow requires complete prefill and first decode evidence\n");
        return 3;
    }
    if (code == 0 && shadow_enabled && !(shadow_prefill && shadow_decode)) {
        std::fprintf(stderr,"[kv-p1] shadow requires distinct prefill and decode samples\n");
        return 3;
    }
    std::fprintf(stderr,
        "[kv-p1] code=%d open=%llu alloc=%llu store_one=%llu store_many=%llu attn_one=%llu attn_many=%llu\n",
        code,(unsigned long long)opens.load(),(unsigned long long)allocs.load(),
        (unsigned long long)store_one.load(),(unsigned long long)store_many.load(),
        (unsigned long long)attn_one.load(),(unsigned long long)attn_many.load());
    return code;
}
