#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <stdexcept>
#include <string>

#include <cublas_v2.h>
#include <herd/module.hpp>
#include <herd/patch.hpp>
#include <herd_kv/kv_extension.hpp>
#include <herd_kv/qwen35_cache_binding.hpp>
#include <herd_kv/qwen4_cache_binding.hpp>
#include <attention_gpu.hpp>
#include <b1_vmm_lease.hpp>
#include <bfla_prefill.hpp>
#include <hachi_gpu.hpp>
#include <hachi_ink_gpu.hpp>
#include <map>
#include <mutex>
#include <new>
#include <set>
#include <unordered_map>
#include <ink_kv_attention.hpp>
#include <inkling2.hpp>
#include <kv_storage_layout.hpp>
#include <qwen35.hpp>
#include <qwen4_kernels.hpp>
#include <mmq.hpp>
#include <lfm2moe.hpp>
#include <runtime.hpp>
#include <qsa_fp16_musa.hpp>
#include <herd/env.hpp>
#include <idx_pool_quant.hpp>
#include <saw4_gpu.hpp>
#include <turbo3_gpu.hpp>
#include <turbo4_gpu.hpp>
#include <vmm_kv_plane.hpp>
#include <strata/poly/kernels.hpp>
#include <strata/kernels/native_mmvq.hpp>
#include <tuple>
#include <utility>

// Only dedicated diagnostic executables define this symbol. A release or
// service executable cannot opt into a layout that failed the quality gate.
extern "C" void herd_cuda_turboquant_diagnostic() __attribute__((weak, visibility("hidden")));

#if defined(__MUSA_BUILD__)
// Wave M8-A (M6-C activation): Weak static binding avoids RTLD_DEFAULT returning nullptr
// when strata-poly is linked without -rdynamic (preserves 0 header coupling with grouped-moe!).
extern "C" __attribute__((weak)) bool herd_imma_qsa_mixed_prep_rN(
    const void* wq_p, float wq_scale, int wq_n_in, int wq_n_out,
    const void* wk_p, float wk_scale, int wk_n_in, int wk_n_out,
    const void* wv_p, float wv_scale, int wv_n_in, int wv_n_out,
    const void* widx_p, float widx_scale, int widx_n_in, int widx_n_out,
    const float* x, float* qg_out, float* q_out,
    const float* q_norm, const float* k_norm,
    void* k_codes, uint16_t* k_scales, void* v_codes, uint16_t* v_scales,
    const float* idx_k_norm, float* idx_raw_ring, float* idx_pool,
    int idx_block, int n_rot, float theta_scale,
    long long pos, long long turn0, int rows, float eps,
    const long long* at, uint16_t* hot_k, uint16_t* hot_v,
    void* stream) noexcept;
extern "C" __attribute__((weak)) bool herd_imma_qsa_mixed_prep_rN_fmt(
    const void* wq_p, float wq_scale, int wq_n_in, int wq_n_out,
    const void* wk_p, float wk_scale, int wk_n_in, int wk_n_out,
    const void* wv_p, float wv_scale, int wv_n_in, int wv_n_out,
    const void* widx_p, float widx_scale, int widx_n_in, int widx_n_out,
    const float* x, float* qg_out, float* q_out,
    const float* q_norm, const float* k_norm,
    void* k_codes, uint16_t* k_scales, void* v_codes, uint16_t* v_scales,
    const float* idx_k_norm, float* idx_raw_ring, float* idx_pool,
    int idx_block, int n_rot, float theta_scale,
    long long pos, long long turn0, int rows, float eps,
    const long long* at, uint16_t* hot_k, uint16_t* hot_v,
    void* stream, int idx_fmt) noexcept;
extern "C" __attribute__((weak)) bool herd_imma_can_perhead128_wo(
    const void* wo_p, int n_in, int n_out, int rows) noexcept;
extern "C" __attribute__((weak)) void herd_imma_arm_pending_perhead128(
    const void* expected_x, void* q8_buf, int n_in, int rows, void* stream) noexcept;
#endif

namespace {
using namespace strata::poly;
using namespace herd::kv;
using herd::turbo_kv::Planes;
using herd::turbo3::KvCodec;

KvLayout layout;
bool extensions_active();
bool q4_vmm;
bool q35_vmm;
const char* layout_name;
constexpr const char* extension_names[]{"HERD_BFLA", "HERD_HACHI"};
const ExtensionV2* providers[2]{};

[[noreturn]] void fail(const char* message) {
    throw std::runtime_error(std::string("turboquant-kv: ") + message);
}
int q4_blk40_ring_rows(const Qwen4* e, int il) noexcept;
int q4_blk40_window_rows(const Qwen4* e, int il) noexcept;

namespace bh {
namespace bi = herd::bfla_ink;
namespace hi = herd::hachi_ink;
namespace qb = herd::bfla;
namespace qh = herd::hachi;
constexpr int seal_interval=128, minimum_seal=1024;

struct Buffer {
    void* data = nullptr;
    size_t bytes = 0;
    ~Buffer() { if (data) cudaFree(data); }
    void* get(size_t n) {
        if (n > bytes) {
            if (data) ck(cudaFree(std::exchange(data,nullptr)),"CUDA attention workspace free");
            bytes = 0;
            ck(cudaMalloc(&data,n),"CUDA attention workspace");
            bytes = n;
        }
        return data;
    }
};
struct Slot {
    bi::Visit index_visit{}, bank_visit{};
    bool indexed = false, banked = false, graph_lease = false;
    uint64_t sealed = 0;
    std::unique_ptr<hi::Bank> bank;
    qb::LayerIndex qwen_index;
    qh::LayerState qwen_bank;
    const void* qwen_keys = nullptr;
    Buffer obs_q;
    int obs_count = 0;
    int64_t obs_start = -1, obs_end = -1;
};
void record_obs(Slot& slot, const void* keys, KvLayout l, const float* q, int heads, int dim, int64_t pos, int n, void* stream) {
    if (n <= 0 || !q) return;
    if (slot.qwen_keys != keys) {
        slot.qwen_keys = keys;
        slot.qwen_index.reset();
        slot.qwen_bank.reset();
        slot.obs_count = 0;
        slot.obs_start = slot.obs_end = -1;
    }
    const int obs_n = std::min(n, 16);
    const size_t hq = size_t(heads) * size_t(dim);
    const size_t cells = size_t(obs_n) * hq;
    auto* dst = static_cast<float*>(slot.obs_q.get(cells * sizeof(float)));
    ck(cudaMemcpyAsync(dst, q + size_t(n - obs_n) * hq, cells * sizeof(float), cudaMemcpyDeviceToDevice, cs(stream)),
       "Hachi obs query copy");
    if (l == KvLayout::saw4k4v) herd::saw4::rotate_query_h128(dst, int(hq), obs_n, stream);
    else if (l == KvLayout::turbo4k3v) herd::turbo4::rotate_query(dst, int(hq), obs_n, stream);
    slot.obs_count = obs_n;
    slot.obs_start = pos + n - obs_n;
    slot.obs_end = pos + n;
}
struct ColdPlane {
    herd::vmm::VmmKvPlane plane;
    std::vector<uint8_t> backing;
    int dense_limit=INT_MAX;
    size_t sealed_at=0;
    void upload(void* stream) {
        ck(cudaMemcpyAsync(plane.data(),backing.data(),backing.size(),cudaMemcpyHostToDevice,cs(stream)),"restore sealed KV");
        ck(cudaStreamSynchronize(cs(stream)),"restore sealed KV completion");
        backing.clear();
        sealed_at=0;
    }
    void download(size_t first,size_t count,uint8_t* dst) const {
        const auto row=plane.row_bytes();
        const auto offset=first*row, bytes=count*row;
        const auto cached=offset<backing.size() ? std::min(bytes,backing.size()-offset) : 0;
        if (cached) std::memcpy(dst,backing.data()+offset,cached);
        if (cached<bytes)
            ck(cudaMemcpy(dst+cached,static_cast<const uint8_t*>(plane.data())+offset+cached,
                          bytes-cached,cudaMemcpyDeviceToHost),"save live KV");
    }
    void restore(void* stream) {
        if (backing.empty()) return;
        if (!plane.ensure_mapped(0,backing.size()/plane.row_bytes(),stream)) throw KvFull("not enough VRAM to restore the sealed KV prefix");
        upload(stream);
    }
    size_t punch(size_t end,void* stream) {
        const auto bytes=plane.punchable_bytes(0,end);
        if (!bytes) return 0;
        const auto row=plane.row_bytes();
        try { backing.resize(std::min(end,(bytes+row-1)/row)*row); }
        catch (const std::bad_alloc&) { return 0; }
        ck(cudaMemcpy(backing.data(),plane.data(),backing.size(),cudaMemcpyDeviceToHost),"park sealed KV");
        const auto freed=plane.punch_hole(0,end,stream,true);
        if (freed) sealed_at=end;
        else backing.clear();
        return freed;
    }
};
struct BatchAttnLayer {
    herd::saw4::RowCaches k, v;
    herd::turbo3::Turbo3SeqsRow dense[8];
    herd::hachi::SkinnyCohort compact;
};
struct BatchAttnLaunch {
    int plan_index = 0;
    int dense_splits = 0;
    herd::hachi::SkinnyLaunch compact{};
    int compact_queries = 0;
    bool all_sparse = false;
};
struct BatchAttnGraph {
    BatchAttnLayer* host = nullptr;
    BatchAttnLayer* device = nullptr;
    std::vector<BatchAttnLaunch> launch;
    int slots = 0;
};
thread_local const BatchAttnGraph* q4_batch_attn_graph = nullptr;

struct State {
    bi::Index index;
    Buffer spans, work, query;
    uint64_t graph_epoch=1, bank_frontier=0, image_generation=0;
    bool graph_live=false, running=false, resealing=false, borrow_values=false, borrow_keys=false;
    float* q4_overflow_score = nullptr;
    size_t q4_overflow_floats = 0;
    bool q4_sealed_recordings_stale = false;
    BatchAttnGraph q4_batch_graph;
    std::vector<qb::GroupRoute> q4_group_routes;
    std::unique_ptr<qh::SealProjectionStreams> q4_proj;
    std::unordered_map<const void*,ColdPlane> planes;
    void restore(void* stream) { for (auto& [_,p]:planes) p.restore(stream); }
    std::unordered_map<unsigned,qb::PromptFrontier> prompts;
    std::map<std::pair<unsigned,unsigned>,Slot> slots;
};
std::unordered_map<void*,State>& states() {
    static std::unordered_map<void*,State> engines;
    return engines;
}
auto slot_key(const VisitV2& v) { return std::pair{v.sequence.slot,v.visit_slot}; }
Status status(bi::Result r) {
    switch (r) {
    case bi::Result::ok: return Status::ok;
    case bi::Result::bad_head_dim: case bi::Result::swa_unsupported: return Status::unsupported;
    case bi::Result::stale: return Status::stale;
    case bi::Result::capture_active: case bi::Result::graph_live: return Status::busy;
    case bi::Result::invalid: return Status::invalid;
    default: return Status::poisoned;
    }
}
void trace(const char* name,const VisitV2& v) {
    if (!herd::seam_trace_enabled()) return;
    static thread_local std::set<std::tuple<unsigned, bool, unsigned>> hits;
    if (hits.emplace(unsigned(v.model), name[0]=='H', v.visit_slot).second)
        std::fprintf(stderr,"[herd] %s CUDA V2 %s attention visit=%u layer=%u\n",name,
                     v.model==Model::inkling2 ? "Inkling2" : v.model==Model::qwen4 ? "Qwen4" : "Qwen35",
                     v.visit_slot,v.physical_layer);
}
const std::vector<Image>& images(const Engine& e, unsigned seq) {
    return seq == unsigned(e.bound()) ? e.images_ : e.seqs_[seq].images;
}

bi::Attention ink_args(State& s,const AttentionV2& a,bool need_images) {
    const auto& v=a.visit;
    auto* e=static_cast<Engine*>(v.engine);
    auto* k=static_cast<const float*>(a.compressed.keys);
    auto* values=static_cast<const float*>(a.compressed.values);
    std::vector<Range> spans;
    if (need_images) {
        spans.reserve(v.num_image_spans);
        for (size_t i=0;i<v.num_image_spans;++i) spans.push_back(v.image_spans[i].rows);
    }
    auto* images=static_cast<Range*>(s.spans.get(spans.size()*sizeof(Range)));
    if (!spans.empty()) {
        ck(cudaMemcpyAsync(images,spans.data(),spans.size()*sizeof(Range),cudaMemcpyHostToDevice,cs(v.stream)),"CUDA image spans");
        ck(cudaStreamSynchronize(cs(v.stream)),"CUDA image spans upload");
    }
    return {a.query,a.relative,a.relative_bias,a.sink,a.sigmoid_gate,k,values,a.output,images,
            int(spans.size()),int(a.query_rows.first),int(a.query_rows.count),int(a.heads),int(a.kv_heads),
            int(a.head_dim),int(a.relative_dim),int(a.relative_extent),e->opt_.max_context,
            int(v.layout)};
}
Status ink_attention(const AttentionV2& a,bool hachi) {
    const auto& v=a.visit;
    auto& s=states()[v.engine];
    auto& slot=s.slots[slot_key(v)];
    const auto end=a.query_rows.first+a.query_rows.count;
    if (hachi && end<minimum_seal) return Status::unsupported;
    if (!hachi && a.query_rows.count<16) return Status::unsupported;
    if (a.device_positions) {
        if (!hachi || a.query_rows.count!=1 || !slot.graph_lease || static_cast<Engine*>(v.engine)->rows_of_ ||
            static_cast<Engine*>(v.engine)->windowed_ || static_cast<Engine*>(v.engine)->win_) return Status::unsupported;
        bi::Attention args{a.query,a.relative,a.relative_bias,a.sink,a.sigmoid_gate,
            static_cast<const float*>(a.compressed.keys),static_cast<const float*>(a.compressed.values),
            a.output,nullptr,0,int(a.query_rows.first),1,int(a.heads),int(a.kv_heads),int(a.head_dim),
            int(a.relative_dim),int(a.relative_extent),static_cast<Engine*>(v.engine)->opt_.max_context,
            int(v.layout),a.device_positions,static_cast<Inkling2*>(v.engine)->score_,
            static_cast<Inkling2*>(v.engine)->score_n_};
        return status(slot.bank->attend_graph_tail(slot.bank_visit,args,s.graph_epoch));
    }
    if (end > v.commit_epoch.committed) return Status::unsupported;
    auto& last=hachi ? slot.bank_visit : slot.index_visit;
    bi::Visit next{v.sequence,v.visit_slot,{v.commit_epoch.layout_generation,last.commit_epoch.revision+1,end},v.image_identity};
    const bool changed=last.image!=next.image;
    const bool reseal=!hachi || s.resealing || !slot.sealed || changed || end<slot.sealed || end-slot.sealed>=seal_interval;
    auto args=ink_args(s,a,reseal);
    auto* inkling=static_cast<Inkling2*>(v.engine);
    args.decode_work=inkling->score_;
    args.decode_work_floats=inkling->score_n_;
    if (hachi) {
        if (!slot.bank) slot.bank=std::make_unique<hi::Bank>(cs(v.stream), s.borrow_values, s.borrow_keys);
        if (slot.banked && changed) {
            if (auto r=slot.bank->on_image_change(next);r!=bi::Result::ok) return status(r);
        }
        if (auto r=reseal ? slot.bank->on_commit(next,args,false,{96,4,8,0.01f}) : slot.bank->advance(next);
            r!=bi::Result::ok) return status(r);
        if (reseal) slot.sealed=end;
        slot.banked=true;
        last=next;
        return status(slot.bank->attend(next,args,false,s.graph_live ? s.graph_epoch : 0));
    }
    if (auto r=changed && slot.indexed ? s.index.on_image_change(next) : s.index.on_commit(next);r!=bi::Result::ok)
        return status(r);
    slot.indexed=true;
    last=next;
    // Select using exact block maxima rather than means; blocks with a
    // negligible softmax mass bound are masked while local/image blocks stay.
    return status(bi::attend_bounded(s.index,next,args,cs(v.stream)));
}
KvCodec codec(KvLayout l) {
    return l==KvLayout::saw4k4v ? KvCodec::kSaw4K4V : l==KvLayout::turbo4k3v ? KvCodec::kTurbo4K3V : KvCodec::kTurbo3V;
}
static void prefill_half_gemm(void* blas, bool transpose_a, int m, int n, int k,
        float alpha, const void* a, int lda, int64_t stride_a, const void* b, int ldb,
        int64_t stride_b, float beta, float* c, int ldc, int64_t stride_c, int batches) {
    const auto status = cublasGemmStridedBatchedEx(static_cast<cublasHandle_t>(blas),
        transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
        a, CUDA_R_16F, lda, stride_a, b, CUDA_R_16F, ldb, stride_b,
        &beta, c, CUDA_R_32F, ldc, stride_c, batches, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("turboquant-kv: sparse prefill GEMM failed: " + std::to_string(int(status)));
}
const qh::Config& q4_hachi_cfg() {
    static const qh::Config c = [] {
        auto cfg = qh::parse_config_from_env();
        const char* p = herd::env_str("HERD_HACHI_MIN_KEYS");
        if (!q4_vmm && (!p || !*p)) cfg.min_seal_keys = std::max(16384, cfg.min_seal_keys);
        return cfg;
    }();
    return c;
}

Status qwen_attention(const AttentionV2& a,bool hachi) {
    const auto& v=a.visit;
    auto* e=static_cast<Engine*>(v.engine);
    if (!hachi && (a.device_positions || e->windowed_ || e->win_)) return Status::unsupported;
    const bool q4=v.model==Model::qwen4;
    if (q4 && q4_blk40_ring_rows(static_cast<Qwen4*>(e), int(v.physical_layer)) > 0) {
        // blk.40 draft layer ring-KV bypasses HachiWare and BFLA.
        return Status::unsupported;
    }
    auto* key_work=q4 ? static_cast<Qwen4*>(e)->kraw_ : static_cast<Qwen35*>(e)->kraw_;
    auto* score=q4 ? static_cast<Qwen4*>(e)->score_ : static_cast<Qwen35*>(e)->score_;
    const auto score_floats=q4 ? static_cast<Qwen4*>(e)->score_floats_ :
        size_t(static_cast<Qwen35*>(e)->chunk_)*a.heads*e->opt_.max_context;
    const char* name=q4 ? "Qwen4" : "Qwen35";
    auto& s=states()[e];
    auto& slot=s.slots[slot_key(v)];
    const auto& c=a.compressed;
    auto* k=static_cast<const int8_t*>(c.keys);
    auto* values=static_cast<const uint8_t*>(c.values);
    const int first=a.query_rows.first, rows=a.query_rows.count;
    const int end = a.device_positions ? int(a.key_rows.count) : (first + rows);
    const int width=a.kv_heads*a.head_dim;
    if (slot.qwen_keys!=k) {
        slot.qwen_keys=k;
        slot.qwen_index.reset();
        slot.qwen_bank.reset();
        slot.obs_count=0;
        slot.obs_start=slot.obs_end=-1;
    }
    const bool vmm_on = q4 ? q4_vmm : q35_vmm;
    if (hachi) {
        static const auto base_cfg=qh::parse_config_from_env();
        auto cfg = q4 ? q4_hachi_cfg() : base_cfg;
        auto& bank=slot.qwen_bank;
        if (bank.sealed && first<bank.seal_end) bank.reset();
        if (first < cfg.min_seal_keys) return Status::unsupported;
        const int n_rot = q4 ? static_cast<Qwen4*>(e)->n_rot_ : static_cast<Qwen35*>(e)->n_rot_;
        const float theta_scale = q4 ? static_cast<Qwen4*>(e)->theta_scale_ : static_cast<Qwen35*>(e)->theta_scale_;
        const bool has_images = !images(*e, v.sequence.slot).empty();
        const auto rope = (!has_images && n_rot > 0 && n_rot <= int(a.head_dim) && (n_rot % 2 == 0) &&
                           theta_scale > 0.0f && theta_scale < 1.0f)
            ? qh::RoPEParams{n_rot, theta_scale} : qh::RoPEParams{};
        if (!bank.sealed) {
            if (e->recording_ && !e->direct_) return Status::unsupported;
            const bool use_cached = slot.obs_count > 0 && slot.obs_end <= first;
            const float* obs_q = use_cached ? static_cast<const float*>(slot.obs_q.data) : nullptr;
            const int obs_n = use_cached ? slot.obs_count : 0;
            const int obs_start = use_cached ? int(slot.obs_start) : -1;
            if (!qh::seal_layer(bank,k,c.key_scales,values,c.value_scales,
                    a.head_dim,a.kv_heads,first,codec(v.layout),cfg,v.stream,
                    obs_q,obs_n,a.heads,a.log_scale,rope,obs_start,
                    nullptr,e->opt_.graphs ? 4096 : 0))
                return Status::unsupported;
            ++s.graph_epoch;
            if (e->opt_.graphs && (vmm_on || e->opt_.batch == 0)) {
                e->drop_recordings();
                e->trim_step_graphs(0, true);
            }
            if (herd_cuda_turboquant_diagnostic && herd::seam_trace_enabled())
                std::fprintf(stderr,"[herd-hachi] CUDA %s seal layer=%u prefix=%lld sink=%d middle=%d recent=%d "
                             "scb_head=%d ranks=%d/%d eb_head=%d kept=%d obs=%d pre_rope=%d\n",name,v.physical_layer,
                             static_cast<long long>(bank.seal_end),bank.sink,bank.mid_len,bank.exact_recent,
                             bank.scb_head,bank.scb_rank_k,bank.scb_rank_v,bank.eb_head,bank.eb_kept,
                             obs_n,bank.rope_n_rot!=0);
        }
        const size_t cells=size_t(rows)*a.heads*a.head_dim;
        const float* query=a.query;
        if (v.layout!=KvLayout::turbo3v) {
            auto* rotated=static_cast<float*>(s.query.get(cells*sizeof(float)));
            ck(cudaMemcpyAsync(rotated,query,cells*sizeof(float),cudaMemcpyDeviceToDevice,cs(v.stream)),"Hachi query copy");
            if (v.layout==KvLayout::saw4k4v) herd::saw4::rotate_query_h128(rotated,a.heads*a.head_dim,rows,v.stream);
            else herd::turbo4::rotate_query(rotated,a.heads*a.head_dim,rows,v.stream);
            query=rotated;
        }
        if (!qh::decode_layer(bank,query,k,c.key_scales,values,c.value_scales,a.output,
            a.head_dim,a.heads,a.kv_heads,first,rows,false,a.log_scale,a.device_positions,end,
            codec(v.layout),v.stream,rope))
            return Status::unsupported;
        // A one-head ablation still reads the other head from the live KV.
        if (vmm_on && s.running && bank.scb_head>=0 && bank.eb_head>=0) {
            const size_t sealed=bank.seal_end;
            const void* const addresses[]{k,c.key_scales,values,c.value_scales};
            size_t available=0;
            for (const auto* ptr:addresses) if (auto i=s.planes.find(ptr);i!=s.planes.end()) {
                if (!i->second.backing.empty()) return Status::ok;
                available+=i->second.plane.punchable_bytes(0,sealed);
            }
            if (available>bank.allocated_bytes()) {
                ck(cudaStreamSynchronize(cs(v.stream)), q4 ? "Qwen4 seal before KV retirement" : "Qwen35 seal before KV retirement");
                size_t freed=0;
                for (const auto* ptr:addresses) if (auto i=s.planes.find(ptr);i!=s.planes.end())
                    freed+=i->second.punch(sealed,v.stream);
                if (freed) {
                    herd::vmm::settle_mappings(e->device_);
                    if (herd::seam_trace_enabled())
                        std::fprintf(stderr,"[herd] %s VMM cold KV released %zu bytes (layer %u, bank %zu bytes)\n",
                                     name,freed,v.physical_layer,bank.allocated_bytes());
                }
            }
        }
        return Status::ok;
    }
    static const auto cfg=qb::parse_config_from_env();
    const int prompt_end = [&] {
        auto it = s.prompts.find(v.sequence.slot);
        return it != s.prompts.end() ? it->second.terminus(first, end) : end;
    }();
    const int limit = qb::sparse_prompt_end(first, end, prompt_end, cfg.protected_tail);
    const int anchor=(std::max(first,cfg.min_keys)+qb::kQueryAlign-1)/qb::kQueryAlign*qb::kQueryAlign;
    if (anchor>=limit ||
        score_floats < herd::turbo3::prefill_reserve_floats(a.heads,a.head_dim)+size_t(4)*a.heads)
        return Status::unsupported;
    auto& idx=slot.qwen_index;
    idx.ensure_capacity(e->opt_.max_context,a.kv_heads);
    idx.invalidate_from(first);
    idx.reserve_rows(end,v.stream);
    while (idx.indexed_rows<end) {
        const int from=idx.indexed_rows, n=std::min(rows,end-from);
        if (v.layout==KvLayout::saw4k4v) herd::saw4::gather_key(k,c.key_scales,key_work,width,from,n,v.stream,true);
        else if (v.layout==KvLayout::turbo4k3v) herd::turbo4::gather(k,key_work,width,from,n,v.stream);
        else qb::gather_q8_keys(k,c.key_scales,key_work,from,n,a.kv_heads,v.stream);
        qb::update_index_f32(idx,key_work,from,n,a.kv_heads,a.head_dim,v.stream);
    }
    idx.remember_queries(a.query,end,rows,a.heads,v.stream);
    const size_t hq=size_t(a.heads)*a.head_dim;
    const auto run=[&](int from,int to,const qb::DevicePlan* plan,const qb::GroupPlan* group_plan) {
        const size_t off=size_t(from-first)*hq;
        herd::turbo3::attend_prefill_turbo3(a.query+off,k,c.key_scales,values,a.output+off,
            a.head_dim,a.heads,a.kv_heads,from,to-from,false,a.log_scale,0,0,false,e->blas_,score,
            score_floats,nullptr,0,v.stream,v.layout==KvLayout::turbo4k3v,
            c.value_scales,codec(v.layout),nullptr,0,plan,prefill_half_gemm,group_plan);
    };
    if (v.layout==KvLayout::saw4k4v) {
        constexpr int group_rows=qb::kQueryGroup;
        const int groups=(limit-anchor+group_rows-1)/group_rows;
        const size_t plan_words=qb::group_plan_words(limit);
        const size_t work_words=qb::group_workspace_words(limit,a.heads);
        const size_t route_bytes=size_t(groups)*sizeof(qb::GroupRoute);
        const size_t route_words=((route_bytes+sizeof(int)-1)/sizeof(int)+3)&~size_t(3);
        const size_t maps_words=(plan_words*size_t(groups)+3)&~size_t(3);
        auto* routes=reinterpret_cast<qb::GroupRoute*>(s.work.get((route_words+maps_words+work_words+4)*sizeof(int)));
        auto* plans=reinterpret_cast<int*>(routes)+route_words;
        auto* workspace=plans+maps_words;
        s.q4_group_routes.resize(size_t(groups));
        ck(cudaMemsetAsync(routes,0,route_bytes,cs(v.stream)),"BFLA grouped routes zero");
        bool any_sparse=false;
        for (int i=0;i<groups;++i) {
            const int cur=anchor+i*group_rows;
            if (qb::plan_prefill_group(idx,cfg,a.query,first,cur,std::min(limit,cur+group_rows),
                    a.heads,a.kv_heads,prompt_end,plans+size_t(i)*plan_words,routes+i,
                    workspace,work_words,v.stream))
                any_sparse=true;
        }
        if (any_sparse) {
            ck(cudaMemcpyAsync(s.q4_group_routes.data(),routes,route_bytes,cudaMemcpyDeviceToHost,cs(v.stream)),
               "BFLA grouped routes readback");
            ck(cudaStreamSynchronize(cs(v.stream)),"BFLA grouped routes sync");
            int dense=first;
            bool hit=false;
            for (int i=0;i<groups;++i) {
                const auto route=s.q4_group_routes[size_t(i)];
                const int cur=anchor+i*group_rows;
                const int stop=std::min(limit,cur+group_rows);
                if (!route.keys || route.keys==stop) continue;
                if (cur>dense) run(dense,cur,nullptr,nullptr);
                dense=stop;
                qb::attend_group_runs(route,plans+size_t(i)*plan_words,cur,stop,
                    [&](int at_row,int group_n,const qb::GroupPlan* group) {
                        run(at_row,at_row+group_n,nullptr,group);
                    });
                hit=true;
            }
            if (hit) {
                if (dense<end) run(dense,end,nullptr,nullptr);
                if (herd_cuda_turboquant_diagnostic && herd::seam_trace_enabled()) {
                    static thread_local unsigned gplans=0;
                    if (gplans++<4)
                        std::fprintf(stderr,"[herd-bfla] CUDA %s grouped plan layer=%u rows=%d\n",
                                     name,v.physical_layer,rows);
                }
                return Status::ok;
            }
        }
        return Status::unsupported;
    }
    const size_t words=qb::plan_workspace_words(end,a.heads);
    auto* work=static_cast<int*>(s.work.get(words*sizeof(int)));
    int cursor=first;
    bool hit=false;
    for (int cur=anchor;cur<limit;cur+=qb::kQueryAlign) {
        const int to=std::min(cur+qb::kQueryAlign,limit), past=std::max(first,cur-3);
        qb::DevicePlan plan{};
        if (!qb::plan_prefill_rows_f32(idx,cfg,a.query+size_t(past-first)*hq,past,cur,to,
                a.heads,a.kv_heads,a.head_dim,prompt_end,work,words,plan,v.stream)) continue;
        if (cursor<cur) run(cursor,cur,nullptr,nullptr);
        run(cur,to,&plan,nullptr);
        if (herd_cuda_turboquant_diagnostic && herd::seam_trace_enabled()) {
            static thread_local unsigned plans = 0;
            if (plans++ < 4) {
                int kept;
                ck(cudaMemcpyAsync(&kept,plan.count,sizeof(kept),cudaMemcpyDeviceToHost,cs(v.stream)),
                   "BFLA diagnostic support readback");
                ck(cudaStreamSynchronize(cs(v.stream)),"BFLA diagnostic support completion");
                std::fprintf(stderr,"[herd-bfla] CUDA %s plan layer=%u anchor=%d rows=%d kept=%d/%d\n",
                             name,v.physical_layer,cur,to-cur,kept,plan.row_capacity);
            }
        }
        cursor=to;
        hit=true;
    }
    if (!hit) return Status::unsupported;
    if (cursor<end) run(cursor,end,nullptr,nullptr);
    return Status::ok;
}
template<bool Hachi>
Status attend(void*,const AttentionV2& a) {
    if (a.visit.is_swa || (a.device_positions && !Hachi))
        return Status::unsupported;
    const auto r=a.visit.model==Model::inkling2 ? ink_attention(a,Hachi) : qwen_attention(a,Hachi);
    if (r==Status::ok) trace(Hachi ? "HachiWare" : "BFLA",a.visit);
    return r;
}
Status reset(void*,const VisitV2& v) {
    auto it=states().find(v.engine);
    if (it==states().end()) return Status::unsupported;
    it->second.index.on_reset(v.sequence);
    it->second.slots.erase(slot_key(v));
    return Status::ok;
}
Status rollback(void*,const VisitV2& v,Range rows) {
    auto it=states().find(v.engine);
    if (it==states().end()) return Status::unsupported;
    auto& s=it->second;
    auto i=s.slots.find(slot_key(v));
    if (i==s.slots.end()) return Status::unsupported;
    auto& slot=i->second;
    slot.qwen_index.invalidate_from(int(rows.first));
    if (slot.qwen_bank.sealed && int64_t(rows.first) < slot.qwen_bank.seal_end) {
        slot.qwen_bank.reset();
        ++s.graph_epoch;
        auto* eng = static_cast<Engine*>(v.engine);
        if (eng->opt_.graphs) {
            eng->drop_recordings();
            eng->trim_step_graphs(0, true);
        }
    }
    if (slot.obs_end > int64_t(rows.first)) {
        slot.obs_count=0;
        slot.obs_start=slot.obs_end=-1;
    }
    const auto rewind=[&](bi::Visit& next) {
        ++next.commit_epoch.revision;
        next.commit_epoch.committed=rows.first;
    };
    if (slot.indexed) {
        rewind(slot.index_visit);
        if (auto r=s.index.on_rollback(slot.index_visit,rows.first);r!=bi::Result::ok) return status(r);
    }
    if (slot.banked) {
        slot.sealed=0;
        rewind(slot.bank_visit);
        if (auto r=slot.bank->on_rollback(slot.bank_visit,rows.first);r!=bi::Result::ok) return status(r);
    }
    return Status::ok;
}
Status load(void* ctx,const ArchiveV2& a) { return reset(ctx,a.visit); }
Status retire(void* ctx,const VisitV2& v,uint64_t) {
    // Inkling's lease can belong to a sequence other than the one currently
    // bound. Its owner retires all leased visits before dispatching callbacks.
    return v.model==Model::inkling2 ? Status::unsupported : reset(ctx,v);
}
constexpr ExtensionV2 provider(bool hachi) {
    ExtensionV2 v{};
    v.abi_version=extension_abi_v2;
    v.size=sizeof(v);
    v.on_reset=reset;
    v.on_rollback=rollback;
    v.on_load=load;
    v.on_graph_epoch_retire=retire;
    if (hachi) v.decode_attend=attend<true>;
    else v.prefill_attend=attend<false>;
    return v;
}
void add(ExtensionRegistryV2& registry) {
    if (registry.add(extension_names[0],provider(false))!=Status::ok ||
        registry.add(extension_names[1],provider(true))!=Status::ok)
        fail("failed to register CUDA V2 providers");
}
} // namespace bh

bool q4_fp16_kv_env_enabled() noexcept {
#if defined(__MUSA_BUILD__)
    static const bool enabled = herd::parse_strict_01_getenv("turboquant-kv", "HERD_MUSA_QSA_FP16_KV", false);
    return enabled;
#else
    return false;
#endif
}

void preflight() {
    layout_name = herd::env_str("HERD_TQ_KV");
    if (!layout_name || !*layout_name) layout_name = "none";
    if (!std::strcmp(layout_name, "none")) layout = KvLayout::native;
    else if (!std::strcmp(layout_name, "turbo3v")) layout = KvLayout::turbo3v;
    else if (!std::strcmp(layout_name, "turbo4k3v")) layout = KvLayout::turbo4k3v;
    else if (!std::strcmp(layout_name, "saw4k4v")) layout = KvLayout::saw4k4v;
    else if (!std::strcmp(layout_name, "q4kv")) layout = KvLayout::q4kv;
    else if (!std::strcmp(layout_name, "turbo4v")) layout = KvLayout::turbo4v;
    else {
        std::fprintf(stderr, "turboquant-kv: invalid HERD_TQ_KV='%s' (expected none|turbo3v|turbo4k3v|saw4k4v|turbo4v|q4kv)\n", layout_name);
        std::abort();
    }
    (void)herd::turbo_kv::b1_vmm::enabled_by_env();
    if (const char* value=herd::env_str("HERD_SAGE_HACHI_VMM"); value && *value && std::strcmp(value,"0")) {
        if (std::strcmp(value,"1") || !herd_cuda_turboquant_diagnostic || layout==KvLayout::native)
            fail("HERD_SAGE_HACHI_VMM=1 requires a diagnostic executable and compressed HERD_TQ_KV");
        q35_vmm=true;
    }
    if (const char* value=herd::env_str("HERD_QWEN4_HACHI_VMM"); value && *value && std::strcmp(value,"0")) {
        if (std::strcmp(value,"1") || !herd_cuda_turboquant_diagnostic || layout==KvLayout::native)
            fail("HERD_QWEN4_HACHI_VMM=1 requires a diagnostic executable and compressed HERD_TQ_KV");
        q4_vmm=true;
    }
    auto& registry = extensions_v2();
    bh::add(registry);
    registry.seal();
    for (unsigned i = 0; i < std::size(providers); ++i) {
        const char* value = herd::env_str(extension_names[i]);
        if (!value || !*value || !std::strcmp(value, "0")) continue;
        if (!std::strcmp(value, "1")) providers[i] = registry.find(extension_names[i]);
        if (!providers[i] || layout == KvLayout::native) {
            std::fprintf(stderr, "turboquant-kv: %s=%s requires a registered CUDA V2 provider and compressed HERD_TQ_KV\n",
                         extension_names[i], value);
            std::abort();
        }
        if (herd::seam_trace_enabled())
            std::fprintf(stderr,"[herd] registered CUDA V2 provider %s for %s\n",
                         extension_names[i],layout_name);
    }
    if (q4_fp16_kv_env_enabled()) {
        if (layout == KvLayout::native || layout != KvLayout::saw4k4v)
            fail("HERD_MUSA_QSA_FP16_KV=1 requires HERD_TQ_KV=saw4k4v (incompatible with native or non-SAW4 layout)");
        if (q4_vmm || q35_vmm)
            fail("HERD_MUSA_QSA_FP16_KV=1 is incompatible with HERD_QWEN4_HACHI_VMM / HERD_SAGE_HACHI_VMM");
        if (extensions_active())
            fail("HERD_MUSA_QSA_FP16_KV=1 is incompatible with HERD_BFLA=1 / HERD_HACHI=1");
    }
}

template<auto Member, class... Args>
bool dispatch(Args&&... args) {
    bool handled = false;
    for (unsigned i = 0; i < std::size(providers); ++i) {
        auto* p = providers[i];
        if (!p || !(p->*Member) ||
            (i && providers[0] && (providers[0]->*Member)==(p->*Member))) continue;
        const auto status = (p->*Member)(p->context, args...);
        if (status == Status::ok) {
            handled = true;
            if constexpr (std::is_same_v<decltype(Member), decltype(&ExtensionV2::prefill_attend)>)
                return true;
        } else if (status != Status::unsupported) {
            throw std::runtime_error(std::string("turboquant-kv: V2 callback rejected by ") + extension_names[i]);
        }
    }
    return handled;
}

bool saw() { return layout == KvLayout::saw4k4v; }
bool turbo4() { return layout == KvLayout::turbo4k3v; }
Planes planes(int width) {
    const size_t groups = width / 128;
    if (layout==KvLayout::q4kv) return {size_t(width),8*groups,144*(size_t(width)/256),0};
    if (layout==KvLayout::turbo4v) return {size_t(width),8*groups,66*groups,0};
    if (saw()) return {64 * groups, 2 * groups, 64 * groups, 2 * groups};
    if (turbo4()) return {66 * groups, 0, 50 * groups, 0};
    return {size_t(width), 8 * groups, 50 * groups, 0};
}
VisitV2 visit(Engine* e, Model model, int seq, int il, int pass, int slot) {
    return {model, layout, {uint64_t(reinterpret_cast<uintptr_t>(e)), 1, uint32_t(seq)},
            uint32_t(il), uint32_t(pass), uint32_t(slot), {uint64_t(layout),e->images_set_,uint64_t(e->pos_)},
            e->rec_call_, {}, {}, {}, e, e->st_, nullptr};
}

struct Cache {
    int8_t* k;
    uint16_t* ks;
    int8_t* v;
    uint16_t* vs;
};
void store(Cache c, const float* k, const float* v, int width, int64_t pos, int n, const long long* at, void* st,
           int64_t ring_mask = 0) {
    if (saw()) {
#if defined(__MUSA_BUILD__)
        herd::saw4::store_kv(k, v, c.k, c.ks, c.v, c.vs, width, pos, n, at, st, ring_mask);
#else
        herd::saw4::store_key(k, c.k, c.ks, width, pos, n, at, st, ring_mask);
        herd::saw4::store_value(v, c.v, c.vs, width, pos, n, at, st, ring_mask);
#endif
    } else {
        if (turbo4()) herd::turbo4::store_key(k, c.k, width, pos, n, at, st);
        else if (at) store_q8_at(k, c.k, c.ks, width, at, n, 0, st);
        else store_q8(k, c.k, c.ks, width, pos, n, st);
        herd::turbo3::store(v, c.v, width, pos, n, at, 0, st);
    }
}

Cache qcache(Qwen35::Block& b) { return {b.k_codes, b.k_scales, b.v_codes, b.v_scales}; }

size_t qprefill_min(const Qwen35* e) {
    return herd::turbo3::prefill_reserve_floats(e->n_head_, e->head_dim_) + size_t(4) * e->n_head_;
}

size_t qprefill_floats(const Qwen35* e) {
    const size_t dense = size_t(e->chunk_) * e->n_head_ * e->opt_.max_context;
    // Masked prefill must keep its window; split-K cannot apply it.
    return e->mask_ >= 0 && e->rows_ >= kStageRows ? std::max(dense, qprefill_min(e)) : dense;
}

void (*original_qgeometry)(Qwen35*);
void qgeometry(Qwen35* e) {
    if (layout==KvLayout::turbo4v || layout==KvLayout::q4kv) fail("turbo4v/q4kv is Inkling2-only");
    original_qgeometry(e);
    if (q35_vmm && (!providers[1] || e->opt_.kv_format != KvFmt::kQ8_0 || e->kv_ring()))
        fail("Qwen35 Hachi VMM requires HERD_HACHI=1 and resident compressed KV");
    if (q35_vmm && e->n_kv_ != 2)
        fail("Qwen35 Hachi VMM requires two KV heads");
}

void qalloc_kv(Qwen35* e) {
    if (extensions_active()) e->opt_.graphs=false;
    if (e->opt_.kv_format != KvFmt::kQ8_0 || e->head_dim_ != 256 || e->n_kv_ <= 0 || e->n_head_ <= 0 ||
        e->n_head_ % e->n_kv_ || e->n_head_ / e->n_kv_ > 8 || e->kv_ring())
        fail("Qwen35 requires --kv q8_0, resident KV, and 256-wide heads");
    size_t grain = 0;
    if (q35_vmm) {
        if (!e->opt_.kv_grow || e->opt_.vram_pool || e->opt_.batch || e->split_ ||
            e->next_ || e->again_ != SIZE_MAX || !e->vmm_ || !herd::vmm::query_vmm_support(e->device_, &grain))
            fail("Qwen35 Hachi VMM requires growable device VMM, no VRAM pool and an unbatched single-card diagnostic");
    }
    const auto alloc = [&](size_t width) -> void* {
        if (!q35_vmm) return e->kv_alloc(width, 1);
        bh::ColdPlane owner;
        if (!owner.plane.reserve(e->opt_.max_context, width, e->device_, e->st_)) fail("reserve Qwen35 KV plane");
        owner.dense_limit = e->opt_.max_context;
        auto* base = owner.plane.data();
        bh::states()[e].planes.emplace(base, std::move(owner));
        e->bufs_.push_back({base, width, 1});
        return base;
    };
    const auto p = planes(e->n_kv_ * e->head_dim_);
    for (int il = 0; il < int(e->blocks_.size()); ++il) {
        auto& b = e->blocks_[il];
        if (!e->runs(il) || b.gdn) continue;
        auto info = visit(e, Model::qwen35, e->bound(), il, 0, il);
        dispatch<&ExtensionV2::preflight>(info);
        b.k_codes = static_cast<int8_t*>(alloc(p.key_codes));
        b.k_scales = p.key_scales ? static_cast<uint16_t*>(alloc(p.key_scales)) : nullptr;
        b.v_codes = static_cast<int8_t*>(alloc(p.value_codes));
        b.v_scales = p.value_scales ? static_cast<uint16_t*>(alloc(p.value_scales)) : nullptr;
        dispatch<&ExtensionV2::on_alloc>(info, e->opt_.max_context);
    }
    const auto fewest = size_t(e->mask_ >= 0 ? std::min(e->opt_.window, e->rows_) : 1);
    e->chunk_ = int(std::clamp<size_t>((size_t(16) << 20) / (size_t(e->n_head_) * e->opt_.max_context), fewest, e->rows_));
    if (!e->axes_) {
        const size_t split = size_t(std::max(e->opt_.window, 2)) * e->n_head_ *
            (saw() ? herd::turbo3::saw_record_floats(e->opt_.max_context)
                   : herd::turbo3::split_record_floats(e->opt_.max_context));
        e->score_ = herd::qwen35_cache::allocate_scores(*e, std::max(qprefill_floats(e), split));
        e->axes_ = static_cast<int32_t*>(e->dmalloc(size_t(e->rows_) * 3 * sizeof(int32_t), "rotary positions"));
        e->h_axes_.resize(size_t(e->rows_) * 3);
    }
}

bool extensions_active() { return providers[0] || providers[1]; }
bool provider_attention(AttentionV2 a, bool prefill, const long long* at, Cache c) {
    if (!extensions_active()) return false;
    std::vector<ImageSpan> images;
    auto* e = static_cast<Engine*>(a.visit.engine);
    const auto& active_images = bh::images(*e, a.visit.sequence.slot);
    images.reserve(active_images.size());
    for (const auto& im : active_images)
        images.push_back({{uint64_t(im.at),uint64_t(im.n)},im.rows,uint32_t(e->n_embd_)});
    if (!images.empty())
        std::memcpy(a.visit.image_identity.data(), &e->images_set_, sizeof(e->images_set_));
    a.visit.image_spans = images.data();
    a.visit.num_image_spans = images.size();
    const auto p = planes(a.kv_heads*a.head_dim);
    const bool inkling = a.visit.model == Model::inkling2;
    a.compressed = {c.k,c.v,c.ks,c.vs,inkling?p.key_bytes():p.key_codes,inkling?p.value_bytes():p.value_codes};
    a.device_positions = at;
    if (a.sink) a.sink_shape = {a.query_rows.count,a.heads,1,a.heads,1};
    if (a.sigmoid_gate) a.gate_shape = {a.query_rows.count,a.heads,a.head_dim,size_t(a.heads)*a.head_dim,a.head_dim};
    return prefill ? dispatch<&ExtensionV2::prefill_attend>(a) : dispatch<&ExtensionV2::decode_attend>(a);
}
void decode(float* q, Cache c, int64_t pos, int n, bool whole, const long long* at, int room,
            float* out, int dim, int heads, int kv_heads, float scale, void* stream,
            float* score, int score_stride, bool exact_saw = false, bool q_rotated = false,
            int window = 0, int ring = 0) {
    if (!q_rotated) {
        if (saw()) herd::saw4::rotate_query_h128(q, heads * dim, n, stream);
        else if (turbo4()) herd::turbo4::rotate_query(q, heads * dim, n, stream);
    }
    herd::turbo3::attend_split_k_decode(q, c.k, c.ks, reinterpret_cast<const uint8_t*>(c.v), out,
        dim, heads, kv_heads, pos, n, whole, scale, stream, false, score, 0, score_stride,
        at, room, turbo4(), c.vs, bh::codec(layout), exact_saw, nullptr, nullptr, window, ring);
}

void qattend(Qwen35* e, Cache c, int il, int seq, float* q, float* out, int64_t pos, int n,
             bool whole, const long long* at, int room) {
    const float scale = 1.f / std::sqrt(float(e->head_dim_));
    const auto codec = saw() ? KvCodec::kSaw4K4V : KvCodec::kTurbo3V;
    const bool prefill = !at && n >= kStageRows;
    auto info = visit(e, Model::qwen35, seq, il, 0, il);
    info.window=e->mask_>=0 ? e->opt_.window : 0;
    const Range rows{uint64_t(pos), uint64_t(n)};
    if (providers[1] && prefill && !whole)
        bh::record_obs(bh::states()[e].slots[bh::slot_key(info)], c.k, layout, q, e->n_head_, e->head_dim_, pos, n, e->st_);
    if (whole || !provider_attention({info, rows, {0, uint64_t(pos+n)}, q, nullptr, nullptr, nullptr, nullptr,
                              c.k, c.v, out, uint32_t(e->n_head_), uint32_t(e->n_kv_), uint32_t(e->head_dim_), 0, 0, scale}, prefill, at, c)) {
        if (q35_vmm) {
            auto& state=bh::states().at(e);
            for (const void* ptr : {static_cast<const void*>(c.k),static_cast<const void*>(c.ks),
                                   static_cast<const void*>(c.v),static_cast<const void*>(c.vs)}) {
                if (auto i=state.planes.find(ptr);i!=state.planes.end() && !i->second.backing.empty())
                    fail("Qwen35 retained decode failed with an unmapped prefix");
            }
        }
        const auto* v = reinterpret_cast<const uint8_t*>(c.v);
        const size_t score_floats = prefill ? qprefill_floats(e) : 0;
        const bool gemm = prefill && score_floats >= qprefill_min(e);
        if (gemm) {
            herd::turbo3::attend_prefill_turbo3(q, c.k, c.ks, v, out, e->head_dim_, e->n_head_, e->n_kv_, pos, n,
                whole, scale, info.window, 0, false, e->blas_, e->score_,
                score_floats, nullptr, 0, e->st_, turbo4(), c.vs, codec, nullptr, 0, nullptr, bh::prefill_half_gemm);
        } else {
            decode(q, c, pos, n, whole, at, room, out, e->head_dim_, e->n_head_, e->n_kv_, scale, e->st_,
                   e->score_, std::max(258, e->opt_.max_context));
        }
        static const bool trace = herd::seam_trace_enabled();
        if (trace) {
            static thread_local unsigned hits[3]{};
            if (hits[gemm ? 0 : n > 1 ? 1 : 2]++ < 4)
                std::fprintf(stderr, "[herd] Qwen35 %s compressed write+%s rows=%d\n",
                             layout_name, gemm ? "prefill" : "decode", n);
        }
    }
    if (!at && !e->windowed_) dispatch<&ExtensionV2::on_commit>(info, rows);
}

void qstore(Qwen35* e, Qwen35::Block& b, int64_t pos, int n) {
    int64_t first;
    const int32_t* axes = e->turns(pos, n, &first);
    const long long* at = e->recording_ ? e->at_ : nullptr;
    e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, n, e->xq_);
    head_norm_rope(e->kraw_, e->head_dim_, fp(b.k_norm), e->k_, e->head_dim_, e->n_kv_, e->n_rot_,
                   e->theta_scale_, first, n, e->rms_eps_, e->st_, nullptr, axes, e->sections_, at ? at + 1 : nullptr);
    store(qcache(b), e->k_, e->v_, e->n_kv_*e->head_dim_, pos, n, at, e->st_);
}
void qrun(Qwen35* e, Qwen35::Block& b, int il, int64_t pos, int n, bool whole) {
    int64_t first;
    const int32_t* axes = e->turns(pos, n, &first);
    const long long* at = e->recording_ ? e->at_ : nullptr;
    e->lin(b.wq, e->xn_, e->qg_, n, e->xq_);
    head_norm_rope(e->qg_, 2*e->head_dim_, fp(b.q_norm), e->q_, e->head_dim_, e->n_head_, e->n_rot_,
                   e->theta_scale_, first, n, e->rms_eps_, e->st_, nullptr, axes, e->sections_, at ? at + 1 : nullptr);
    qstore(e, b, pos, n);
    qattend(e, qcache(b), il, e->bound(), e->q_, e->att_, pos, n, whole, at, at ? e->room(n) : 0);
    mul_sigmoid(e->att_, e->qg_ + e->head_dim_, e->head_dim_, n*e->n_head_, 2*e->head_dim_, false, e->st_);
    e->lin(b.wo, e->att_, e->ao_, n);
}
void qrows(Qwen35* e, Qwen35::Block& b, int il, int n) {
    const int width = e->n_kv_*e->head_dim_, hq = e->n_head_*e->head_dim_;
    e->lin(b.wq, e->xn_, e->qg_, n, e->xq_);
    e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, n, e->xq_);
    head_norm_rope_rows(e->qg_, 2*e->head_dim_, fp(b.q_norm), e->q_, e->head_dim_, e->n_head_, e->n_rot_,
                        e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, e->at_ + 1);
    head_norm_rope_rows(e->kraw_, e->head_dim_, fp(b.k_norm), e->k_, e->head_dim_, e->n_kv_, e->n_rot_,
                        e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, e->at_ + 1);
    for (int i = 0; i < n;) {
        const auto& r = e->rows_of_[i];
        int m = i+1 < n && e->rows_of_[i+1].seq == r.seq ? 2 : 1;
        auto buf = [&](auto* p) { return p ? static_cast<decltype(p)>(e->seq_buf(r.seq,p)) : nullptr; };
        Cache c{buf(b.k_codes),buf(b.k_scales),buf(b.v_codes),buf(b.v_scales)};
        const auto* at = e->at_ + 2*i;
        store(c,e->k_+size_t(i)*width,e->v_+size_t(i)*width,width,r.pos,m,at,e->st_);
        const auto old = std::exchange(e->pos_,r.pos);
        const int room = e->room(m);
        e->pos_ = old;
        qattend(e,c,il,r.seq,e->q_+size_t(i)*hq,e->att_+size_t(i)*hq,r.pos,m,false,at,room);
        i += m;
    }
    mul_sigmoid(e->att_, e->qg_+e->head_dim_, e->head_dim_, n*e->n_head_, 2*e->head_dim_, false,e->st_);
    e->lin(b.wo,e->att_,e->ao_,n);
    static const bool trace = herd::seam_trace_enabled();
    static thread_local unsigned hits{};
    if (trace && n > 1 && hits++ < 4)
        std::fprintf(stderr, "[herd] Qwen35 %s compressed write+rows-decode rows=%d\n", layout_name, n);
}
void qattn(Qwen35* e, Qwen35::Block& b, int il, int64_t pos, int n) {
    if (e->rows_of_) return qrows(e, b, il, n);
    qrun(e, b, il, pos, n, false);
}
void qblock(Qwen35* e, Qwen35::Block& b, int il, int64_t pos, int n) { qrun(e,b,il,pos,n,true); }
void qprefetch(Qwen35*, int, int) {} // Resident compressed planes require no native staging.

// Native-only combinations never allocate compressed planes. Once a slot has
// compressed planes, none of its forwards or archives enter the native owner.
inline bool q4_prep5in1_heads_ok(int n_head, int n_kv) noexcept {
    return (n_head == 16 && n_kv == 2) || (n_head == 8 && n_kv == 1);
}
#if defined(__MUSA_BUILD__)
extern "C" void herd_musa_sym_tp2_on_q4_geometry(void* qwen4_ptr) noexcept __attribute__((weak));
#endif

bool q4compressed(const Qwen4* e) {
    return e->opt_.kv_format == KvFmt::kQ8_0 && !e->basinkv_on() && !e->kv_ring();
}
bool q4_fp16_kv_active(const Qwen4* e) noexcept {
    return e && q4_fp16_kv_env_enabled() && q4compressed(e);
}
#if defined(__MUSA_BUILD__)
inline constexpr bool q4_sibling_tree_armed_match(const Qwen4*, int, int64_t* = nullptr) noexcept {
    return false;
}
#endif
Planes q4_planes(const Qwen4* e) {
    const int width = e->n_kv_ * e->head_dim_;
    if (q4_fp16_kv_active(e)) {
        return {size_t(width) * sizeof(uint16_t), 0, size_t(width) * sizeof(uint16_t), 0};
    }
    return planes(width);
}
void (*original_q4geometry)(Qwen4*);
void q4geometry(Qwen4* e) {
    if (layout==KvLayout::turbo4v || layout==KvLayout::q4kv) fail("turbo4v/q4kv is Inkling2-only");
    original_q4geometry(e);
    if (q4_vmm && (!providers[1] || !q4compressed(e)))
        fail("Qwen4 Hachi VMM requires HERD_HACHI=1 and resident compressed KV");
    if (extensions_active() && !q4compressed(e))
        fail("Qwen4 (qwen4exp) BFLA/Hachi require resident compressed KV");
    if (providers[1] && e->n_kv_ != 2)
        fail("Qwen4 (qwen4exp) Hachi requires two KV heads");
    if (!q4compressed(e)) {
        if (q4_fp16_kv_env_enabled())
            fail("HERD_MUSA_QSA_FP16_KV=1 requires resident compressed Qwen4 KV (--kv q8_0 without BasinKV/ring)");
        if (herd::seam_trace_enabled())
            std::fprintf(stderr, "[herd] Qwen4 native KV (--kv is not q8_0, BasinKV, or streamed KV)\n");
#if defined(__MUSA_BUILD__)
        if (herd_musa_sym_tp2_on_q4_geometry) herd_musa_sym_tp2_on_q4_geometry(e);
#endif
        return;
    }
    if (e->head_dim_ != 256 || e->n_head_ / e->n_kv_ > 8)
        fail("Qwen4 (qwen4exp) compressed KV requires 256-wide heads and at most eight query heads per KV head");
    if (q4_fp16_kv_active(e)) {
        if (e->head_dim_ != 256 || !q4_prep5in1_heads_ok(e->n_head_, e->n_kv_))
            fail("HERD_MUSA_QSA_FP16_KV=1 requires Qwen4 head_dim=256 and (n_head,n_kv) in {(16,2),(8,1)}");
        if (!saw() || q4_vmm || extensions_active())
            fail("HERD_MUSA_QSA_FP16_KV=1 requires HERD_TQ_KV=saw4k4v without BFLA/Hachi/VMM");
    }
    const int window = std::max(2, e->opt_.window ? e->opt_.window : 8);
    for (size_t i = 0; i < e->compress_ratios_.size(); ++i) {
        const int ratio = e->compress_ratios_[i];
        if (ratio > 0 && !e->rec_layers_[i] &&
            (e->idx_dim_ < e->n_rot_ || ratio > Qwen4::kIdxRawRing - window ||
             ratio > e->idx_top_k_ || e->idx_top_k_ % ratio))
            fail("Qwen4 (qwen4exp) incompatible QSA indexer geometry");
    }
#if defined(__MUSA_BUILD__)
    if (herd_musa_sym_tp2_on_q4_geometry) herd_musa_sym_tp2_on_q4_geometry(e);
#endif
}

Cache q4cache(Qwen4* e, const Qwen4::Block& b, int seq) {
    if (seq == e->bound()) return {b.k_codes, b.k_scales, b.v_codes, b.v_scales};
    auto buf = [&](auto* p) { return p ? static_cast<decltype(p)>(e->seq_buf(seq, p)) : nullptr; };
    return {buf(b.k_codes), buf(b.k_scales), buf(b.v_codes), buf(b.v_scales)};
}

#if defined(__MUSA_BUILD__)
constexpr bool q4_hot_tail_enabled() noexcept { return true; }

enum HotTailSeqState : uint8_t {
    kHotTailSync = 0,
    kHotTailHotAhead = 1,
    kHotTailColdAhead = 2,
};

struct Q4HotTailArena {
    uint16_t* base = nullptr;
    int device = 0;
    int n_seqs = 0;
    int n_qsa = 0;
    size_t plane_elems = 0;
    std::vector<int> layer_to_qsa;
    std::vector<uint8_t> seq_state;
};

std::mutex& q4_hot_tail_mu() {
    static std::mutex mu;
    return mu;
}

std::unordered_map<const Engine*, Q4HotTailArena>& q4_hot_tail_map() {
    static std::unordered_map<const Engine*, Q4HotTailArena> m;
    return m;
}

#if defined(__MUSA_BUILD__)
extern "C" void herd_musa_prewarm_qsa_done_cnt(void* stream) noexcept __attribute__((weak));
extern "C" void herd_musa_free_qsa_done_cnt(int dev) noexcept __attribute__((weak));
extern "C" void herd_musa_pre_engine_destroy(void* engine_ptr) noexcept __attribute__((weak));
#endif

void q4_hot_tail_init(Qwen4* e) {
    if (q4_fp16_kv_active(e)) return;
    if (!q4_hot_tail_enabled() || !saw() || e->head_dim_ != 256 || !q4_prep5in1_heads_ok(e->n_head_, e->n_kv_))
        return;
    {
        std::lock_guard<std::mutex> lk(q4_hot_tail_mu());
        if (q4_hot_tail_map().count(e)) return;
    }
    std::vector<int> l2q(e->blocks_.size(), -1);
    int n_qsa = 0;
    for (int il = 0; il < int(e->blocks_.size()); ++il) {
        if (il >= e->n_layer_ || !e->runs(il) || e->blocks_[size_t(il)].gdn) continue;
        l2q[size_t(il)] = n_qsa++;
    }
    if (n_qsa <= 0) return;
    constexpr int kHotTailSlots = 128;
    static_assert(kHotTailSlots == herd::saw4::kHotTailSlots);
    const int n_seqs = std::max(1, e->opt_.batch + 1);
    const size_t plane_elems = size_t(kHotTailSlots) * size_t(e->n_kv_) * size_t(e->head_dim_);
    const size_t total_elems = size_t(n_qsa) * size_t(n_seqs) * 2u * plane_elems;
    const size_t total_bytes = total_elems * sizeof(uint16_t);
    int prev_dev = 0;
    ck(cudaGetDevice(&prev_dev), "Q4 hot-tail query device");
    struct RestoreDev {
        int dev;
        ~RestoreDev() { (void)cudaSetDevice(dev); }
    } restore{prev_dev};
    if (prev_dev != e->device_) ck(cudaSetDevice(e->device_), "Q4 hot-tail set device");
    uint16_t* base = nullptr;
    ck(cudaMalloc(&base, total_bytes), "Q4 hot-tail arena alloc");
    ck(cudaMemset(base, 0, total_bytes), "Q4 hot-tail arena zero");
    Q4HotTailArena arena{};
    arena.base = base;
    arena.device = e->device_;
    arena.n_seqs = n_seqs;
    arena.n_qsa = n_qsa;
    arena.plane_elems = plane_elems;
    arena.layer_to_qsa = std::move(l2q);
    arena.seq_state.assign(size_t(n_seqs), kHotTailSync);
    std::lock_guard<std::mutex> lk(q4_hot_tail_mu());
    auto [it, inserted] = q4_hot_tail_map().emplace(e, std::move(arena));
    if (!inserted) (void)cudaFree(base);
#if defined(__MUSA_BUILD__)
    if (herd_musa_prewarm_qsa_done_cnt && e->st_) herd_musa_prewarm_qsa_done_cnt(e->st_);
#endif
}

bool q4_hot_tail_has(const Engine* e) {
    std::lock_guard<std::mutex> lk(q4_hot_tail_mu());
    return q4_hot_tail_map().count(e) != 0;
}

uint8_t q4_hot_tail_get_state(const Engine* e, int seq) {
    std::lock_guard<std::mutex> lk(q4_hot_tail_mu());
    auto it = q4_hot_tail_map().find(e);
    if (it == q4_hot_tail_map().end()) return kHotTailSync;
    const auto& a = it->second;
    if (seq < 0 || seq >= int(a.seq_state.size())) return kHotTailSync;
    return a.seq_state[size_t(seq)];
}

void q4_hot_tail_set_state(const Engine* e, int seq, uint8_t st) {
    std::lock_guard<std::mutex> lk(q4_hot_tail_mu());
    auto it = q4_hot_tail_map().find(e);
    if (it == q4_hot_tail_map().end()) return;
    auto& a = it->second;
    if (seq < 0 || seq >= int(a.seq_state.size())) return;
    a.seq_state[size_t(seq)] = st;
}

bool q4_hot_tail_ptrs(const Qwen4* e, int il, int seq, uint16_t*& hk, uint16_t*& hv) {
    hk = nullptr;
    hv = nullptr;
    std::lock_guard<std::mutex> lk(q4_hot_tail_mu());
    auto it = q4_hot_tail_map().find(e);
    if (it == q4_hot_tail_map().end()) return false;
    const auto& a = it->second;
    if (!a.base || il < 0 || il >= int(a.layer_to_qsa.size()) || seq < 0 || seq >= a.n_seqs) return false;
    const int qi = a.layer_to_qsa[size_t(il)];
    if (qi < 0) return false;
    const size_t slot = (size_t(qi) * size_t(a.n_seqs) + size_t(seq)) * 2u;
    hk = a.base + slot * a.plane_elems;
    hv = hk + a.plane_elems;
    return true;
}

void q4_hot_tail_free(Engine* e) {
    Q4HotTailArena arena{};
    {
        std::lock_guard<std::mutex> lk(q4_hot_tail_mu());
        auto it = q4_hot_tail_map().find(e);
        if (it == q4_hot_tail_map().end()) return;
        arena = std::move(it->second);
        q4_hot_tail_map().erase(it);
    }
    if (!arena.base) return;
    int prev_dev = 0;
    const bool got = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (got && prev_dev != arena.device) (void)cudaSetDevice(arena.device);
    if (e && e->st_) (void)cudaStreamSynchronize(cs(e->st_));
    (void)cudaFree(arena.base);
    if (got && prev_dev != arena.device) (void)cudaSetDevice(prev_dev);
}

void q4_hot_tail_copy_seq(Engine* e, int from, int to) {
    if (from == to || from < 0 || to < 0) return;
    uint16_t* base = nullptr;
    int device = 0, n_seqs = 0, n_qsa = 0;
    size_t plane_elems = 0;
    uint8_t from_st = kHotTailSync;
    {
        std::lock_guard<std::mutex> lk(q4_hot_tail_mu());
        auto it = q4_hot_tail_map().find(e);
        if (it == q4_hot_tail_map().end()) return;
        auto& a = it->second;
        if (!a.base || from >= a.n_seqs || to >= a.n_seqs) return;
        if (from < int(a.seq_state.size()) && to < int(a.seq_state.size())) {
            from_st = a.seq_state[size_t(from)];
            a.seq_state[size_t(to)] = from_st;
        }
        if (from_st == kHotTailColdAhead) return;
        base = a.base;
        device = a.device;
        n_seqs = a.n_seqs;
        n_qsa = a.n_qsa;
        plane_elems = a.plane_elems;
    }
    int prev_dev = 0;
    ck(cudaGetDevice(&prev_dev), "Q4 hot-tail copy_seq query device");
    struct RestoreDev {
        int dev;
        ~RestoreDev() { (void)cudaSetDevice(dev); }
    } restore{prev_dev};
    if (prev_dev != device) ck(cudaSetDevice(device), "Q4 hot-tail copy_seq set device");
    const size_t pair_elems = 2u * plane_elems;
    const size_t pair_bytes = pair_elems * sizeof(uint16_t);
    for (int qi = 0; qi < n_qsa; ++qi) {
        const uint16_t* src = base + (size_t(qi) * size_t(n_seqs) + size_t(from)) * pair_elems;
        uint16_t* dst = base + (size_t(qi) * size_t(n_seqs) + size_t(to)) * pair_elems;
        ck(cudaMemcpyAsync(dst, src, pair_bytes, cudaMemcpyDeviceToDevice, cs(e->st_)),
           "Q4 hot-tail copy_seq");
    }
}

void q4_flush_hot_tail_layer(Qwen4* e, const Qwen4::Block& b, int il, int seq, int64_t end_pos) {
    if (end_pos <= 0 || (end_pos & (herd::saw4::kHotTailBlock - 1)) == 0) return;
    uint16_t *hk = nullptr, *hv = nullptr;
    if (!q4_hot_tail_ptrs(e, il, seq, hk, hv)) return;
    const int64_t first = end_pos & ~int64_t(herd::saw4::kHotTailBlock - 1);
    const int rows = int(end_pos - first);
    const Cache c = q4cache(e, b, seq);
    if (!c.k || !c.ks || !c.v || !c.vs) return;
    herd::saw4::saw4_flush_hot_range_musa(hk, hv, c.k, c.ks, c.v, c.vs, e->n_kv_, first, rows, e->st_);
}

void q4_restore_hot_tail_layer(Qwen4* e, const Qwen4::Block& b, int il, int seq, int64_t end_pos) {
    if (end_pos <= 0 || (end_pos & (herd::saw4::kHotTailBlock - 1)) == 0) return;
    uint16_t *hk = nullptr, *hv = nullptr;
    if (!q4_hot_tail_ptrs(e, il, seq, hk, hv)) return;
    const int64_t r_start = end_pos & ~int64_t(herd::saw4::kHotTailBlock - 1);
    const int r_rows = int(end_pos - r_start);
    const Cache c = q4cache(e, b, seq);
    if (!c.k || !c.ks || !c.v || !c.vs) return;
    herd::saw4::saw4_restore_hot_from_saw_musa(
        c.k, c.ks, c.v, c.vs, hk, hv, e->n_kv_, r_start, r_rows, e->st_);
}

int64_t q4_hot_tail_resolve_pos(const Qwen4* q4, int seq, int64_t pos) noexcept {
    if (pos >= 0) return pos;
    if (seq == q4->bound_) return q4->pos_;
    if (seq >= 0 && seq < int(q4->seqs_.size())) return q4->seqs_[size_t(seq)].pos;
    return 0;
}

void q4_hot_tail_sync_all_layers(Qwen4* q4, int seq, int64_t pos) {
    if (!q4 || !q4_hot_tail_has(q4)) return;
    const uint8_t cur_st = q4_hot_tail_get_state(q4, seq);
    // Wave M10-M2: Graph replay can advance hot_k/hot_v while seq_state remains kHotTailSync;
    // never early-return on Sync — flush any non-ColdAhead state (HotAhead or Sync) before cold writes.
    const int64_t cur_pos = q4_hot_tail_resolve_pos(q4, seq, pos);
    if (cur_pos > 0 && (cur_pos & (herd::saw4::kHotTailBlock - 1)) != 0) {
        int prev_dev = 0;
        ck(cudaGetDevice(&prev_dev), "Q4 hot-tail sync query device");
        struct RestoreDev {
            int dev;
            ~RestoreDev() { (void)cudaSetDevice(dev); }
        } restore{prev_dev};
        if (prev_dev != q4->device_) ck(cudaSetDevice(q4->device_), "Q4 hot-tail sync set device");
        for (int il = 0; il < int(q4->blocks_.size()); ++il) {
            const auto& b = q4->blocks_[size_t(il)];
            if (!q4->runs(il) || b.gdn) continue;
            if (cur_st == kHotTailHotAhead || cur_st == kHotTailSync) q4_flush_hot_tail_layer(q4, b, il, seq, cur_pos);
            else if (cur_st == kHotTailColdAhead) q4_restore_hot_tail_layer(q4, b, il, seq, cur_pos);
        }
    }
    q4_hot_tail_set_state(q4, seq, kHotTailSync);
}

void q4_hot_tail_prepare_batch_seq_one(Qwen4* q4, int seq, int64_t pos) {
    if (!q4 || !q4_hot_tail_has(q4)) return;
    const uint8_t cur_st = q4_hot_tail_get_state(q4, seq);
    // Wave M8-D (Bug A2): Single-seq MUSA Graph replay advances hot_k/hot_v without
    // re-entering host q4attn(), so seq_state can remain kHotTailSync while hot_tail
    // holds unarchived rows. Flush any non-kHotTailColdAhead state (HotAhead or Sync)
    // while strictly skipping ColdAhead so we never overwrite newer cold SAW4 rows.
    if (cur_st != kHotTailColdAhead) {
        static_assert(kHotTailHotAhead != kHotTailColdAhead && kHotTailSync != kHotTailColdAhead,
                      "Both kHotTailHotAhead and kHotTailSync must flush hot_tail before batch");
        const int64_t cur_pos = q4_hot_tail_resolve_pos(q4, seq, pos);
        if (cur_pos > 0 && (cur_pos & (herd::saw4::kHotTailBlock - 1)) != 0) {
            int prev_dev = 0;
            ck(cudaGetDevice(&prev_dev), "Q4 hot-tail prepare_batch query device");
            struct RestoreDev {
                int dev;
                ~RestoreDev() { (void)cudaSetDevice(dev); }
            } restore{prev_dev};
            if (prev_dev != q4->device_) ck(cudaSetDevice(q4->device_), "Q4 hot-tail prepare_batch set device");
            for (int il = 0; il < int(q4->blocks_.size()); ++il) {
                const auto& b = q4->blocks_[size_t(il)];
                if (!q4->runs(il) || b.gdn) continue;
                q4_flush_hot_tail_layer(q4, b, il, seq, cur_pos);
            }
        }
    }
    q4_hot_tail_set_state(q4, seq, kHotTailColdAhead);
}

void q4_hot_tail_prepare_batch_seq(Engine* e, int seq, int64_t pos) {
    for (Engine* cur = e; cur != nullptr; cur = cur->next_.get()) {
        if (auto* q4 = dynamic_cast<Qwen4*>(cur)) {
            q4_hot_tail_prepare_batch_seq_one(q4, seq, pos);
        }
    }
}

void q4_hot_tail_prepare_single_seq(Engine* e, int seq, int64_t pos) {
    auto* q4 = dynamic_cast<Qwen4*>(e);
    if (!q4 || !q4_hot_tail_has(q4)) return;
    const uint8_t cur_st = q4_hot_tail_get_state(q4, seq);
    if (cur_st == kHotTailColdAhead) {
        const int64_t cur_pos = q4_hot_tail_resolve_pos(q4, seq, pos);
        if (cur_pos > 0 && (cur_pos & (herd::saw4::kHotTailBlock - 1)) != 0) {
            int prev_dev = 0;
            ck(cudaGetDevice(&prev_dev), "Q4 hot-tail prepare_single query device");
            struct RestoreDev {
                int dev;
                ~RestoreDev() { (void)cudaSetDevice(dev); }
            } restore{prev_dev};
            if (prev_dev != q4->device_) ck(cudaSetDevice(q4->device_), "Q4 hot-tail prepare_single set device");
            for (int il = 0; il < int(q4->blocks_.size()); ++il) {
                const auto& b = q4->blocks_[size_t(il)];
                if (!q4->runs(il) || b.gdn) continue;
                q4_restore_hot_tail_layer(q4, b, il, seq, cur_pos);
            }
        }
    }
    q4_hot_tail_set_state(q4, seq, kHotTailHotAhead);
}

void q4_hot_tail_mark_hot_ahead_one(Qwen4* q4, int seq, bool preserve_cold) {
    if (!q4 || !q4_hot_tail_has(q4)) return;
    // For downstream PP engines in the chain, never overwrite kHotTailColdAhead
    // so a stage1 prepare_single(e1, seq) still restores cold->hot when needed.
    if (preserve_cold && q4_hot_tail_get_state(q4, seq) == kHotTailColdAhead) return;
    q4_hot_tail_set_state(q4, seq, kHotTailHotAhead);
}
#endif

herd::idx_pool_quant::IdxPoolFmt q4_idx_pool_fmt(const Qwen4* e) noexcept {
    using herd::idx_pool_quant::IdxPoolFmt;
    if (!e || e->idx_dim_ != herd::idx_pool_quant::kIdxDim) return IdxPoolFmt::kFp32;
    if (q4_fp16_kv_active(e)) return IdxPoolFmt::kFp32;
    return herd::idx_pool_quant::parse_env_fmt(e->opt_.max_context);
}

size_t q4_idx_pool_block_bytes(const Qwen4* e) noexcept {
    if (!e || e->idx_dim_ != herd::idx_pool_quant::kIdxDim)
        return e ? size_t(e->idx_dim_) * sizeof(float) : 0;
    return herd::idx_pool_quant::block_bytes(q4_idx_pool_fmt(e));
}

int q4_block_index(const Qwen4* e, const Qwen4::Block& b) noexcept {
    if (!e || e->blocks_.empty()) return -1;
    const ptrdiff_t idx = &b - e->blocks_.data();
    return (idx >= 0 && idx < ptrdiff_t(e->blocks_.size())) ? int(idx) : -1;
}

int q4_blk40_ring_rows(const Qwen4* e, int il) noexcept {
    if (!e || !saw() || q4_fp16_kv_active(e)) return 0;
    if (il < e->n_layer_ || il >= int(e->blocks_.size()) || e->blocks_[size_t(il)].gdn) return 0;
    const char* v = herd::env_str("HERD_BLK40_RING");
    if (v && v[0] != '\0') {
        if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0)
            return 0;
        if (std::strcmp(v, "auto") != 0 && std::strcmp(v, "AUTO") != 0) {
            char* end = nullptr;
            const long long parsed = std::strtoll(v, &end, 10);
            if (end && *end == '\0' && parsed >= 1024 && parsed <= (1LL << 24) &&
                (parsed & (parsed - 1)) == 0) {
                return int(parsed) < e->opt_.max_context ? int(parsed) : 0;
            }
            return 0;
        }
    }
#if defined(__MUSA_BUILD__)
    if (e->opt_.max_context >= 262144 || (e->opt_.batch >= 2 && e->opt_.max_context >= 131072)) {
        constexpr int kDefaultBlk40Ring = 16384;
        return kDefaultBlk40Ring < e->opt_.max_context ? kDefaultBlk40Ring : 0;
    }
#endif
    return 0;
}

int q4_blk40_window_rows(const Qwen4* e, int il) noexcept {
    const int r = q4_blk40_ring_rows(e, il);
    return r > 0 ? (r >> 1) : 0;
}

bool q4_block_has_idx(const Qwen4* e, const Qwen4::Block& b, int il) noexcept {
    return b.idx_block > 0 && b.idx_pool != nullptr && q4_blk40_ring_rows(e, il) == 0;
}

void q4alloc(Qwen4* e) {
    if (!q4compressed(e))
        reinterpret_cast<herd::qwen4_cache::Allocate>(herd::qwen4_cache::original)(e);
    herd::qwen4_cache::bind_recurrent(*e);
    if (!q4compressed(e)) return;
    const auto p = q4_planes(e);
    const size_t idx_raw_bytes = size_t(e->idx_dim_) * sizeof(float);
    const size_t idx_pool_bytes = q4_idx_pool_block_bytes(e);
    if (!e->axes_ && !q4_vmm && e->vmm_ && !e->opt_.kv_grow) {
        const int64_t cap_rows = e->opt_.kv_resident > 0
            ? std::min<int64_t>(e->opt_.max_context, e->opt_.kv_resident)
            : int64_t(e->opt_.max_context);
        size_t slot_kv_bytes = 0;
        for (int il = 0; il < int(e->blocks_.size()); ++il) {
            const auto& b = e->blocks_[il];
            if (!e->runs(il) || b.gdn) continue;
            const int blk40_ring = q4_blk40_ring_rows(e, il);
            const int64_t layer_rows = blk40_ring > 0 ? int64_t(blk40_ring) : cap_rows;
            slot_kv_bytes += size_t(layer_rows) * (p.key_codes + p.key_scales + p.value_codes + p.value_scales);
            if (b.idx_block > 0 && blk40_ring == 0)
                slot_kv_bytes += size_t((cap_rows + b.idx_block - 1) / b.idx_block) * idx_pool_bytes;
        }
        const size_t eager_kv_bytes = slot_kv_bytes * size_t(std::max(1, e->opt_.batch + 1));
        size_t free_b = 0, total_b = 0;
        (void)cudaMemGetInfo(&free_b, &total_b);
        constexpr size_t kExpertAndRuntimeHeadroom = size_t(8) << 30;
        if (free_b == 0 || eager_kv_bytes + kExpertAndRuntimeHeadroom > free_b) {
            e->opt_.kv_grow = true;
            std::fprintf(stderr,
                         "[herd] turboquant-kv: auto-enabling VMM on-demand kv_grow on dev=%d "
                         "(max_context=%d batch=%d eager --kv-whole needs %zu MiB, free=%zu MiB)\n",
                         e->device_, e->opt_.max_context, e->opt_.batch,
                         eager_kv_bytes >> 20, free_b >> 20);
        }
    }
    size_t grain=0;
    int min_seal=0;
    if (q4_vmm) {
        if (!e->opt_.kv_grow || e->opt_.vram_pool || e->opt_.batch || e->split_ ||
            e->next_ || e->again_!=SIZE_MAX || !e->vmm_ || !herd::vmm::query_vmm_support(e->device_,&grain))
            fail("Qwen4 Hachi VMM requires growable device VMM, no VRAM pool and an unbatched single-card diagnostic");
        min_seal=bh::qh::parse_config_from_env().min_seal_keys;
        grain=std::max(grain,size_t(65536));
    }
    bool reclaimable=false;
    const auto alloc=[&](size_t width, int dense_limit) -> void* {
        // Hachi reads the committed prefix of a dense decode, not its new row.
        // A plane with no full chunk before the native QSA boundary can never
        // be reclaimed. Keep that plane with the normal growable KV owner.
        if (!q4_vmm || dense_limit<=min_seal || size_t(dense_limit-1)*width<grain)
            return e->kv_alloc(width,1);
        reclaimable=true;
        bh::ColdPlane owner;
        if (!owner.plane.reserve(e->opt_.max_context,width,e->device_,e->st_)) fail("reserve Qwen4 KV plane");
        owner.dense_limit=dense_limit;
        auto* base=owner.plane.data();
        bh::states()[e].planes.emplace(base,std::move(owner));
        e->bufs_.push_back({base,width,1});
        return base;
    };
    int min_ratio = 0;
    for (int il = 0; il < int(e->blocks_.size()); ++il) {
        auto& b = e->blocks_[il];
        if (!e->runs(il) || b.gdn) continue;
        const int blk40_ring = q4_blk40_ring_rows(e, il);
        if (blk40_ring > 0) {
            b.k_codes = static_cast<int8_t*>(e->seq_alloc(size_t(blk40_ring) * p.key_codes, "blk40 ring K codes"));
            b.k_scales = p.key_scales ? static_cast<uint16_t*>(e->seq_alloc(size_t(blk40_ring) * p.key_scales, "blk40 ring K scales")) : nullptr;
            b.v_codes = static_cast<int8_t*>(e->seq_alloc(size_t(blk40_ring) * p.value_codes, "blk40 ring V codes"));
            b.v_scales = p.value_scales ? static_cast<uint16_t*>(e->seq_alloc(size_t(blk40_ring) * p.value_scales, "blk40 ring V scales")) : nullptr;
            b.idx_block = 0;
            b.idx_raw_ring = nullptr;
            b.idx_pool = nullptr;
            continue;
        }
        const int limit=b.idx_block ? std::min(e->opt_.max_context,e->qsa_dense_limit(b.idx_block)) : e->opt_.max_context;
        b.k_codes = static_cast<int8_t*>(alloc(p.key_codes,limit));
        b.k_scales = p.key_scales ? static_cast<uint16_t*>(alloc(p.key_scales,limit)) : nullptr;
        b.v_codes = static_cast<int8_t*>(alloc(p.value_codes,limit));
        b.v_scales = p.value_scales ? static_cast<uint16_t*>(alloc(p.value_scales,limit)) : nullptr;
        if (b.idx_block > 0) {
            b.idx_raw_ring = static_cast<float*>(e->seq_alloc(Qwen4::kIdxRawRing * idx_raw_bytes, "QSA indexer raw ring"));
            b.idx_pool = static_cast<float*>(e->kv_alloc(idx_pool_bytes, b.idx_block));
            min_ratio = min_ratio ? std::min(min_ratio, b.idx_block) : b.idx_block;
        }
    }
    if (q4_vmm && !reclaimable)
        fail("Qwen4 Hachi VMM cannot reclaim a complete page before the dense attention boundary");
    // Slot rebinding only walks Engine's existing buffers. Scratch lives on
    // the engine stream and keeps a stable address across graph replays.
    if (e->axes_) return;
#if defined(__MUSA_BUILD__)
    q4_hot_tail_init(e);
    herd_musa_prewarm_qsa_topk_ws(e->device_);
#endif
    constexpr size_t budget = size_t(16) << 20;
    const size_t dense_per_row = size_t(e->n_head_) * e->opt_.max_context;
    e->chunk_ = int(std::clamp<size_t>(budget / dense_per_row, 1, e->rows_));
    const size_t dense = (q4compressed(e) && !q4_fp16_kv_active(e)) ? 0 : (e->chunk_ * dense_per_row);
    const size_t split = size_t(e->n_head_) * herd::turbo3::split_record_floats(e->opt_.max_context);
    const size_t index_rows = (e->opt_.max_context >= 524288)
        ? std::max<size_t>(size_t(std::max(e->opt_.window, 2)), 16u)
        : std::max<size_t>(size_t(std::max(e->opt_.window, 2)), 64u);
    const size_t index = min_ratio
        ? index_rows * (e->opt_.max_context / min_ratio)
        : 0;
    const size_t prefill_min = herd::turbo3::prefill_reserve_floats(e->n_head_, e->head_dim_) +
        std::max<size_t>(size_t(4) * e->n_head_, size_t(std::clamp(e->rows_, 1, 256)) * size_t(e->n_head_) * 512);
    const size_t saw_batch_rows = (e->opt_.max_context >= 524288)
        ? size_t(2)
        : size_t(std::clamp(e->opt_.window, 2, 4));
    const size_t batched_saw = (saw() && e->opt_.batch >= 2 && q4_prep5in1_heads_ok(e->n_head_, e->n_kv_))
        ? size_t(std::min(e->opt_.batch, 4)) * saw_batch_rows *
          size_t(e->n_head_) * herd::turbo3::saw_record_floats(int(e->opt_.max_context))
        : 0;
    e->score_floats_ = std::max({dense, split, index, prefill_min, batched_saw});
    e->score_ = static_cast<float*>(e->dmalloc(e->score_floats_ * sizeof(float), "Qwen4 compressed attention scores"));
    if (providers[1]) {
        auto& st = bh::states()[e];
        if (!st.q4_proj) st.q4_proj = std::make_unique<bh::qh::SealProjectionStreams>();
        if (saw() && e->opt_.batch != 0)
            st.q4_proj->reserve(bh::qh::SealProjectionStreams::lanes);
        if (layout != KvLayout::turbo3v)
            st.query.get(size_t(std::max(e->rows_, 16)) * size_t(e->n_head_) * size_t(e->head_dim_) * sizeof(float));
    }
    if (saw() && e->opt_.batch != 0 && q4_prep5in1_heads_ok(e->n_head_, e->n_kv_)) {
        const size_t slice = size_t(2) * e->n_head_ * herd::turbo3::saw_record_floats(int(e->opt_.max_context));
        const size_t arena = e->score_floats_;
        if (8 * slice > arena && 7 * slice <= arena) {
            auto& st = bh::states()[e];
            const size_t per = slice / e->n_head_;
            st.q4_overflow_floats = (8 * slice - arena + per - 1) / per * per;
            st.q4_overflow_score = static_cast<float*>(e->dmalloc(st.q4_overflow_floats * sizeof(float),
                                                                  "Qwen4 batched SAW split records"));
        }
    }
    e->axes_ = static_cast<int32_t*>(e->dmalloc(size_t(e->rows_) * 3 * sizeof(int32_t), "Qwen4 rotary positions"));
    e->blk_axes_ = static_cast<int32_t*>(e->dmalloc(size_t(e->rows_) * 3 * sizeof(int32_t), "Qwen4 indexer rotary positions"));
    e->h_axes_.resize(size_t(e->rows_) * 3);
    e->h_blk_axes_.resize(size_t(e->rows_) * 3);
    const size_t counters = sizeof(unsigned) * size_t(std::max({16, (e->hc_lr_ + 31) / 32, (e->n_embd_ + 31) / 32}));
    e->gr_q8_cnt_ = static_cast<unsigned*>(e->dmalloc(counters, "GR Q8_1 counters"));
    e->zero_vram(e->gr_q8_cnt_, counters);
    if (e->hc_lr_ % 32 == 0)
        e->gr_lo_q8_ = e->dmalloc(8 * strata::kernels::native_q8_1_bytes(e->hc_lr_), "GR lo Q8_1 scratch");
    if (e->has_ple_ && e->runs(e->ple_layer_)) {
        e->ple_ring_.assign(size_t(e->opt_.batch + 1), {});
        for (auto& ring : e->ple_ring_) ring.fill(e->ple_eos_);
        const size_t rows = e->rows_;
        e->ple_idx_.resize(rows * e->ple_n_heads_);
        e->h_ple_emb_ = static_cast<float*>(e->hmalloc(rows * e->ple_dim_ * sizeof(float), "pinned PLE embeddings"));
        cudaStream_t stream = nullptr;
        ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "ple_stream");
        e->ple_stream_ = stream;
        cudaEvent_t event = nullptr;
        ck(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "ev_ple");
        e->ev_ple_ = event;
        e->start_ple_warmer();
    }
}

bool q4_saw4_store_rows_ready(const Qwen4* e, int n) noexcept {
    return n > 1 && n <= RowCaches::kMax && e->at_ && saw();
}

void (*original_q4_idx_store_pool)(Qwen4*, Qwen4::Block&, int64_t, int) = nullptr;
void q4_idx_store_pool_hook(Qwen4* e, Qwen4::Block& b, int64_t pos, int n) {
    if (!e || b.idx_block <= 0 || !b.idx_raw_ring || !b.idx_pool) return;
    if (!q4compressed(e)) return original_q4_idx_store_pool(e, b, pos, n);
    const int idx_fmt = int(q4_idx_pool_fmt(e));
    if (idx_fmt == 0) return original_q4_idx_store_pool(e, b, pos, n);
    int64_t first = pos;
    (void)e->turns(pos, n, &first);
    const auto* at = e->recording_ ? e->at_ : nullptr;
    const int32_t* baxes = e->recording_ ? nullptr : e->block_turns(pos, n, b.idx_block);
    herd::saw4::q4_idx_store_pool_quant(
        e->idx_kraw_, fp(b.idx_k_norm), b.idx_raw_ring, b.idx_pool,
        e->idx_dim_, b.idx_block, e->n_rot_, e->theta_scale_, e->sections_,
        pos, first, n, e->rms_eps_, idx_fmt, e->st_, at, baxes);
}

void (*original_q4store)(Qwen4*, Qwen4::Block&, int64_t, int, bool);
void q4store(Qwen4* e, Qwen4::Block& b, int64_t pos, int n, bool projected) {
    if (!q4compressed(e)) return original_q4store(e, b, pos, n, projected);
    // Wave M10-N3 (DRWB): Multi-sequence batched KV store when rows_of_ is active (blk.40 commit).
    // Uses 1x lin_mixed + 1x head_norm_rope_rows + 1x store_kv_rows (0 new GPU kernels, 0-ULP exact).
    if (e->rows_of_ && e->n_rows_of_ == n && q4_saw4_store_rows_ready(e, n)) {
        bool any_hot = false;
#if defined(__MUSA_BUILD__)
        const ptrdiff_t b_idx_r = &b - e->blocks_.data();
        const int il_r = (b_idx_r >= 0 && b_idx_r < ptrdiff_t(e->blocks_.size())) ? int(b_idx_r) : -1;
        // The draft block is not part of the hot-tail arena.
        if (il_r >= 0 && il_r < e->n_layer_) {
            for (int r = 0; r < n; ++r) {
                uint16_t *hk = nullptr, *hv = nullptr;
                if (q4_hot_tail_ptrs(e, il_r, e->rows_of_[r].seq, hk, hv)) {
                    any_hot = true;
                    break;
                }
            }
        }
#endif
        if (!any_hot) {
            if (!projected) {
                const Dev* w[]{&b.wk, &b.wv};
                float* y[]{e->kraw_, e->v_};
                if (!e->lin_mixed(w, y, 2, n)) e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, n, e->xq_);
            }
            head_norm_rope_rows(e->kraw_, e->head_dim_, fp(b.k_norm), e->k_, e->head_dim_, e->n_kv_, e->n_rot_,
                                e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, e->at_ + 1);
            const int kv_width = e->n_kv_ * e->head_dim_;
#if defined(__MUSA_BUILD__)
            if (q4_fp16_kv_active(e)) {
                herd::qsa_fp16::Fp16RowCaches fkc{}, fvc{};
                for (int r = 0; r < n; ++r) {
                    const auto c = q4cache(e, b, e->rows_of_[r].seq);
                    fkc.ptr[r] = reinterpret_cast<uint16_t*>(c.k);
                    fvc.ptr[r] = reinterpret_cast<uint16_t*>(c.v);
                }
                herd::qsa_fp16::store_fp16_rows_musa(e->k_, e->v_, fkc, fvc, kv_width, n, e->at_, e->st_);
                return;
            }
#endif
            const int blk40_ring_r = q4_blk40_ring_rows(e, q4_block_index(e, b));
            const int64_t ring_mask_r = blk40_ring_r > 0 ? int64_t(blk40_ring_r - 1) : 0;
            herd::saw4::RowCaches skc{}, svc{};
            for (int r = 0; r < n; ++r) {
                const int seq = e->rows_of_[r].seq;
                const auto c = q4cache(e, b, seq);
                skc.codes[r] = c.k;
                skc.scales[r] = c.ks;
                svc.codes[r] = c.v;
                svc.scales[r] = c.vs;
            }
#if defined(__MUSA_BUILD__)
            herd::saw4::store_kv_rows(e->k_, e->v_, skc, svc, kv_width, n, e->at_, e->st_, ring_mask_r);
#else
            herd::saw4::store_key_rows(e->k_, skc, kv_width, n, e->at_, e->st_, ring_mask_r);
            herd::saw4::store_value_rows(e->v_, svc, kv_width, n, e->at_, e->st_, ring_mask_r);
#endif
            return;
        }
    }
    int64_t first;
    const auto* axes = e->turns(pos, n, &first);
    const auto* at = e->recording_ ? e->at_ : nullptr;
    if (!projected) {
        const Dev* w[]{&b.wk, &b.wv};
        float* y[]{e->kraw_, e->v_};
        if (!e->lin_mixed(w, y, 2, n)) e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, n, e->xq_);
    }
#if defined(__MUSA_BUILD__)
    int64_t st_base = pos;
    const bool sibling_tree_kv = q4_fp16_kv_active(e) && q4_sibling_tree_armed_match(e, n, &st_base);
    if (sibling_tree_kv && !axes && at) {
        head_norm_rope_rows(e->kraw_, e->head_dim_, fp(b.k_norm), e->k_, e->head_dim_, e->n_kv_, e->n_rot_,
                            e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, at + 1);
    } else
#endif
    head_norm_rope(e->kraw_, e->head_dim_, fp(b.k_norm), e->k_, e->head_dim_, e->n_kv_, e->n_rot_,
                   e->theta_scale_, first, n, e->rms_eps_, e->st_, nullptr, axes, e->sections_, at ? at + 1 : nullptr);
#if defined(__MUSA_BUILD__)
    if (q4_fp16_kv_active(e)) {
        const auto c = q4cache(e, b, e->bound());
        if (sibling_tree_kv) {
            herd::qsa_fp16::store_fp16_sibling_tree_musa(
                e->k_, e->v_,
                reinterpret_cast<uint16_t*>(c.k), reinterpret_cast<uint16_t*>(c.v),
                e->n_kv_ * e->head_dim_, st_base >= 0 ? st_base : pos, n, at, nullptr, e->st_);
            return;
        }
        herd::qsa_fp16::store_fp16_musa(
            e->k_, e->v_,
            reinterpret_cast<uint16_t*>(c.k), reinterpret_cast<uint16_t*>(c.v),
            e->n_kv_ * e->head_dim_, pos, n, at, e->st_);
        return;
    }
    uint16_t *hot_k = nullptr, *hot_v = nullptr;
    const ptrdiff_t b_idx = &b - e->blocks_.data();
    const int il_store = (b_idx >= 0 && b_idx < ptrdiff_t(e->blocks_.size())) ? int(b_idx) : -1;
    const bool has_hot = (il_store >= 0) && q4_hot_tail_ptrs(e, il_store, e->bound(), hot_k, hot_v);
    // Synchronize all QSA layers before non-recording SAW4 writes / prefill attention:
    // HOT_AHEAD -> flush unarchived hot-tail prefix; COLD_AHEAD -> restore trailing SAW4 rows into hot_tail.
    if (has_hot && !e->recording_) {
        q4_hot_tail_sync_all_layers(e, e->bound(), pos);
    }
#endif
    const int blk40_ring_s = q4_blk40_ring_rows(e, q4_block_index(e, b));
    const int64_t ring_mask_s = blk40_ring_s > 0 ? int64_t(blk40_ring_s - 1) : 0;
    store(q4cache(e, b, e->bound()), e->k_, e->v_, e->n_kv_ * e->head_dim_, pos, n, at, e->st_, ring_mask_s);
#if defined(__MUSA_BUILD__)
    if (has_hot) {
        herd::saw4::saw4_fill_hot_from_kv_musa(e->k_, e->v_, hot_k, hot_v, e->n_kv_, pos, n, at, e->st_);
        if (!e->recording_) q4_hot_tail_set_state(e, e->bound(), kHotTailSync);
    }
#endif
}

void q4project_out(Qwen4* e, const Qwen4::Block& b, int n) {
    const bool quant = b.wo.p && b.wo.type != kTypeF32 && b.wo.type != kTypeBF16 &&
        !(e->mmq_ && n >= kStageRows && Mmq::fits(int(b.wo.type), b.wo.n_out, b.wo.n_in));
    if (quant) {
        q4_mul_sigmoid_q8_1(e->att_, e->qg_, e->q8_, e->head_dim_, e->n_head_, n, e->st_);
        e->lin(b.wo, e->att_, e->ao_, n, e->q8_);
    } else {
        mul_sigmoid(e->att_, e->qg_ + e->head_dim_, e->head_dim_, n * e->n_head_, 2 * e->head_dim_, false, e->st_);
        e->lin(b.wo, e->att_, e->ao_, n);
    }
}

void q4trace(const char* path, int layer, int rows, bool indexed, bool batch = false) {
    static const bool trace = herd::seam_trace_enabled();
    if (!trace) return;
    static thread_local unsigned hits[2][2][2]{};
    if (hits[indexed][batch][rows > 1]++ < 8)
        std::fprintf(stderr, "[herd] Qwen4 %s compressed write+%s layer=%d rows=%d%s\n",
                     layout_name, path, layer, rows, batch ? " batch" : "");
}

#if defined(__MUSA_BUILD__)
constexpr bool q4_wo_perhead128_enabled() noexcept { return false; }

bool q4_can_perhead128_wo(const Qwen4* e, const Qwen4::Block& b, int n) noexcept {
    if (!e || !q4_wo_perhead128_enabled() || e->opt_.dump || !e->q8_ || !e->qg_ || !b.wo.p) return false;
    if (n < 1 || n > 16 || e->head_dim_ != 256 || e->n_head_ * e->head_dim_ != int(b.wo.n_in)) return false;
    if (&herd_imma_can_perhead128_wo == nullptr || &herd_imma_arm_pending_perhead128 == nullptr) return false;
    return herd_imma_can_perhead128_wo(b.wo.p, int(b.wo.n_in), int(b.wo.n_out), n);
}
#endif

void q4apply(Qwen4* e, const Qwen4::Block& b, Cache c, int seq, int il, int row, int64_t pos, int n,
             const long long* at, int room, const float* idx_pool, bool sparse, bool batch, bool q_rotated = false,
             const uint16_t* hot_k = nullptr, const uint16_t* hot_v = nullptr,
             bool* out_ph128_done = nullptr) {
    (void)hot_k;
    (void)hot_v;
    if (out_ph128_done) *out_ph128_done = false;
    const int dim = e->head_dim_, heads = e->n_head_, kv = e->n_kv_;
    const size_t hq = size_t(heads) * dim;
    float* q = e->q_ + row * hq;
    float* out = e->att_ + row * hq;
#if defined(__MUSA_BUILD__)
    if (q4_fp16_kv_active(e)) {
        const auto* k_fp16 = reinterpret_cast<const uint16_t*>(c.k);
        const auto* v_fp16 = reinterpret_cast<const uint16_t*>(c.v);
        if (sparse) {
            const int max_blocks = std::max(1, int((at ? room : pos + n) / b.idx_block));
            const int chunk = at ? n : std::max(1, int(std::min<size_t>(size_t(n), e->score_floats_ / size_t(max_blocks))));
            const size_t iq = size_t(e->idx_heads_) * e->idx_dim_;
            constexpr bool qsa_fast_topk_on = true;
            for (int off = 0; off < n; off += chunk) {
                const int m = std::min(chunk, n - off);
                const auto* ai = at ? at + 2 * off : nullptr;
                int64_t st_base = pos;
                const bool sib_sparse = (!batch && row == 0 && off == 0 && m == n &&
                                         q4_sibling_tree_armed_match(e, n, &st_base));
                if (sib_sparse) {
                    herd::saw4::q4_qsa_score_sibling_tree_musa(
                        e->idx_q_ + (row + off) * iq, idx_pool, e->score_, max_blocks, max_blocks,
                        e->idx_heads_, e->idx_dim_, b.idx_block, st_base >= 0 ? st_base : pos, m, ai, e->st_,
                        int(q4_idx_pool_fmt(e)));
                    herd::saw4::q4_qsa_topk_sibling_tree_musa(
                        e->score_, max_blocks, e->qsa_sel_ids_, e->qsa_sel_cap_, e->qsa_sel_count_,
                        e->qsa_top_blocks(b.idx_block), b.idx_block, st_base >= 0 ? st_base : pos, m, ai, e->st_);
                } else {
                    if (qsa_fast_topk_on) {
                        herd::saw4::q4_qsa_score_musa(e->idx_q_ + (row + off) * iq, idx_pool, e->score_, max_blocks, max_blocks,
                                                      e->idx_heads_, e->idx_dim_, b.idx_block, pos + off, m, ai, e->st_,
                                                      int(q4_idx_pool_fmt(e)));
                        herd::saw4::q4_qsa_topk_musa(e->score_, max_blocks, e->qsa_sel_ids_, e->qsa_sel_cap_, e->qsa_sel_count_,
                                                     e->qsa_top_blocks(b.idx_block), b.idx_block, pos + off, m, ai, e->st_);
                    } else {
                        q4_qsa_score(e->idx_q_ + (row + off) * iq, idx_pool, e->score_, max_blocks, max_blocks,
                                     e->idx_heads_, e->idx_dim_, b.idx_block, pos + off, m, e->st_, ai);
                        q4_qsa_topk(e->score_, max_blocks, e->qsa_sel_ids_, e->qsa_sel_cap_, e->qsa_sel_count_,
                                    e->qsa_top_blocks(b.idx_block), b.idx_block, pos + off, m, e->st_, ai);
                    }
                }
                const bool try_ph128_sel = (out_ph128_done != nullptr && !e->opt_.dump && row == 0 && !batch && off == 0 && m == n &&
                                            q4_can_perhead128_wo(e, b, n));
                bool ph_done = false;
                if (sib_sparse) {
                    herd::qsa_fp16::attend_fp16_selected_sibling_tree_musa(
                        q + off * hq, k_fp16, v_fp16,
                        e->qsa_sel_ids_, e->qsa_sel_count_, e->qsa_sel_cap_,
                        st_base >= 0 ? st_base : pos, m, ai, out + off * hq,
                        heads, kv, m, e->attn_scale_, e->score_, e->score_floats_, e->st_,
                        try_ph128_sel ? e->qg_ : nullptr, try_ph128_sel ? e->q8_ : nullptr,
                        try_ph128_sel ? &ph_done : nullptr);
                } else {
                    herd::qsa_fp16::attend_fp16_selected_musa(
                        q + off * hq, k_fp16, v_fp16,
                        e->qsa_sel_ids_, e->qsa_sel_count_, e->qsa_sel_cap_,
                        pos + off, m, ai, out + off * hq,
                        heads, kv, m, e->attn_scale_, e->score_, e->score_floats_, e->st_,
                        try_ph128_sel ? e->qg_ : nullptr, try_ph128_sel ? e->q8_ : nullptr,
                        try_ph128_sel ? &ph_done : nullptr);
                }
                if (ph_done) {
                    herd_imma_arm_pending_perhead128(e->att_, e->q8_, int(b.wo.n_in), n, e->st_);
                    *out_ph128_done = true;
                }
            }
            q4trace("fp16-qsa", il, n, true, batch);
            return;
        }
        if (!at && n >= kStageRows && e->awork_ != nullptr && e->blas_ != nullptr) {
            attend_batch(e->blas_, q, k_fp16, v_fp16, pos, n, e->score_, e->score_floats_,
                         e->awork_, out, dim, heads, kv, e->attn_scale_, e->st_, 0, 0, false);
            q4trace("fp16-prefill", il, n, false, batch);
            return;
        }
        const bool try_ph128_dec = (out_ph128_done != nullptr && !e->opt_.dump && row == 0 && !batch &&
                                    q4_can_perhead128_wo(e, b, n));
        bool ph_done = false;
        int64_t st_base = pos;
        if (!batch && row == 0 && q4_sibling_tree_armed_match(e, n, &st_base)) {
            herd::qsa_fp16::attend_fp16_dense_sibling_tree_musa(
                q, k_fp16, v_fp16, out, heads, kv, st_base >= 0 ? st_base : pos, n,
                e->attn_scale_, e->st_, e->score_, int(e->score_floats_ / heads), at, room,
                try_ph128_dec ? e->qg_ : nullptr, try_ph128_dec ? e->q8_ : nullptr,
                try_ph128_dec ? &ph_done : nullptr);
            if (ph_done) {
                herd_imma_arm_pending_perhead128(e->att_, e->q8_, int(b.wo.n_in), n, e->st_);
                *out_ph128_done = true;
            }
            q4trace("fp16-sibling-tree", il, n, false, batch);
            return;
        }
        herd::qsa_fp16::attend_fp16_dense_musa(
            q, k_fp16, v_fp16, out, heads, kv, pos, n, false,
            e->attn_scale_, e->st_, e->score_, int(e->score_floats_ / heads), at, room,
            try_ph128_dec ? e->qg_ : nullptr, try_ph128_dec ? e->q8_ : nullptr,
            try_ph128_dec ? &ph_done : nullptr);
        if (ph_done) {
            herd_imma_arm_pending_perhead128(e->att_, e->q8_, int(b.wo.n_in), n, e->st_);
            *out_ph128_done = true;
        }
        q4trace("fp16-decode", il, n, false, batch);
        return;
    }
#endif
    auto* v = reinterpret_cast<const uint8_t*>(c.v);
    const KvCodec codec = bh::codec(layout);
    const int blk40_ring = q4_blk40_ring_rows(e, il);
    const int blk40_win = q4_blk40_window_rows(e, il);
    // Do not approximate the native QSA index or drop its selected support.
    // blk.40 ring-KV also bypasses BFLA/HachiWare observation and attention.
    if (!q_rotated && !sparse && blk40_ring == 0 && bh::images(*e, seq).empty() && extensions_active()) {
        const auto info=visit(e,Model::qwen4,seq,il,0,il);
        const Range rows{uint64_t(pos),uint64_t(n)};
        const int avail = at ? room : int(pos + n);
        if (providers[1] && !at && n >= kStageRows && !e->recording_)
            bh::record_obs(bh::states()[e].slots[bh::slot_key(info)], c.k, layout, q, heads, dim, pos, n, e->st_);
        if (provider_attention({info,rows,{0,uint64_t(avail)},q,nullptr,nullptr,nullptr,nullptr,
                                c.k,c.v,out,uint32_t(heads),uint32_t(kv),uint32_t(dim),0,0,e->attn_scale_},
                               !at && n>=kStageRows,at,c)) return;
    }
    if (q4_vmm) {
        auto& state=bh::states().at(e);
        for (const void* ptr : {static_cast<const void*>(c.k),static_cast<const void*>(c.ks),
                               static_cast<const void*>(c.v),static_cast<const void*>(c.vs)}) {
            if (auto i=state.planes.find(ptr);i!=state.planes.end() && !i->second.backing.empty())
                fail("Qwen4 retained decode failed with an unmapped prefix");
        }
    }
    if (sparse) {
        const int max_blocks = std::max(1, int((at ? room : pos + n) / b.idx_block));
        const int chunk = at ? n : std::max(1, int(std::min<size_t>(size_t(n), e->score_floats_ / size_t(max_blocks))));
        const size_t iq = size_t(e->idx_heads_) * e->idx_dim_;
        if (!q_rotated) {
            if (saw()) herd::saw4::rotate_query_h128(q, int(hq), n, e->st_);
            else if (turbo4()) herd::turbo4::rotate_query(q, int(hq), n, e->st_);
        }
#if defined(__MUSA_BUILD__)
        uint16_t *sh_k = nullptr, *sh_v = nullptr;
        const bool sel_hot = !batch && saw() && dim == 256 && heads == kv * 8 &&
            q4_hot_tail_ptrs(e, il, seq, sh_k, sh_v);
#endif
#if defined(__MUSA_BUILD__)
        constexpr bool qsa_fast_topk_on = true;
#endif
        for (int off = 0; off < n; off += chunk) {
            const int m = std::min(chunk, n - off);
            const auto* ai = at ? at + 2 * off : nullptr;
            // Selected-bucket hint: host-resolved upper bound on visible selected keys in
            // hip launcher): host-resolved upper bound on visible selected keys in
            // this chunk. sel_count(token) = n_kv when n_kv/idx_block <= top_blocks,
            // else top_blocks*idx_block + (n_kv % idx_block), with n_kv = pos+off+j+1
            // (topk kernel writes exactly this; counts stay device-side, no D2H).
            // at!=nullptr keeps hint=-1 (device positions are not host-visible).
            int split_room_hint = -1;
            if (!ai) {
                const int top_blocks = e->qsa_top_blocks(b.idx_block);
                int64_t hint = 0;
                for (int j = 0; j < m; ++j) {
                    const int64_t n_kv = int64_t(pos) + off + j + 1;
                    const int64_t cnt = (n_kv / b.idx_block <= top_blocks)
                        ? n_kv
                        : int64_t(top_blocks) * b.idx_block + (n_kv % b.idx_block);
                    if (cnt > hint) hint = cnt;
                }
                if (hint > e->qsa_sel_cap_) hint = e->qsa_sel_cap_;
                split_room_hint = int(hint);
            }
#if defined(__MUSA_BUILD__)
            const int idx_fmt = int(q4_idx_pool_fmt(e));
            if (qsa_fast_topk_on) {
                herd::saw4::q4_qsa_score_musa(e->idx_q_ + (row + off) * iq, idx_pool, e->score_, max_blocks, max_blocks,
                                              e->idx_heads_, e->idx_dim_, b.idx_block, pos + off, m, ai, e->st_, idx_fmt);
                herd::saw4::q4_qsa_topk_musa(e->score_, max_blocks, e->qsa_sel_ids_, e->qsa_sel_cap_, e->qsa_sel_count_,
                                             e->qsa_top_blocks(b.idx_block), b.idx_block, pos + off, m, ai, e->st_);
            } else
#endif
            {
                const int idx_fmt_fb = int(q4_idx_pool_fmt(e));
                if (idx_fmt_fb != 0) {
                    herd::saw4::q4_qsa_score_quant(e->idx_q_ + (row + off) * iq, idx_pool, e->score_, max_blocks, max_blocks,
                                                   e->idx_heads_, e->idx_dim_, b.idx_block, pos + off, m, idx_fmt_fb, e->st_, ai);
                } else {
                    q4_qsa_score(e->idx_q_ + (row + off) * iq, idx_pool, e->score_, max_blocks, max_blocks,
                                 e->idx_heads_, e->idx_dim_, b.idx_block, pos + off, m, e->st_, ai);
                }
                q4_qsa_topk(e->score_, max_blocks, e->qsa_sel_ids_, e->qsa_sel_cap_, e->qsa_sel_count_,
                            e->qsa_top_blocks(b.idx_block), b.idx_block, pos + off, m, e->st_, ai);
            }
#if defined(__MUSA_BUILD__)
            if (sel_hot) {
                const bool try_ph128_sel = (out_ph128_done != nullptr && row == 0 && !batch && off == 0 && m == n &&
                                            q4_can_perhead128_wo(e, b, n));
                bool ph_done = false;
                herd::saw4::attend_saw4_selected_hot_tail_musa(
                    q + off * hq, c.k, c.ks, v, c.vs, sh_k, sh_v,
                    e->qsa_sel_ids_, e->qsa_sel_count_, e->qsa_sel_cap_,
                    pos + off, m, ai, out + off * hq,
                    heads, kv, m, e->attn_scale_, e->score_, e->score_floats_, e->st_,
                    try_ph128_sel ? e->qg_ : nullptr, try_ph128_sel ? e->q8_ : nullptr,
                    try_ph128_sel ? &ph_done : nullptr, split_room_hint);
                if (ph_done) {
                    herd_imma_arm_pending_perhead128(e->att_, e->q8_, int(b.wo.n_in), n, e->st_);
                    *out_ph128_done = true;
                }
                continue;
            }
#endif
            herd::turbo3::attend_selected_turbo3(q + off * hq, c.k, c.ks, v, c.vs, codec,
                e->qsa_sel_ids_, e->qsa_sel_count_, e->qsa_sel_cap_, out + off * hq,
                heads, kv, m, e->attn_scale_, e->score_, e->score_floats_, e->st_, split_room_hint);
        }
        q4trace("qsa", il, n, true, batch);
    } else if (!at && n >= kStageRows && e->score_floats_ >=
               herd::turbo3::prefill_reserve_floats(heads, dim) + size_t(4) * heads) {
        herd::turbo3::attend_prefill_turbo3(q, c.k, c.ks, v, out, dim, heads, kv, pos, n,
            false, e->attn_scale_, blk40_win, blk40_ring, false, e->blas_, e->score_, e->score_floats_,
            nullptr, 0, e->st_, turbo4(), c.vs, codec, nullptr, 0, nullptr, bh::prefill_half_gemm);
        q4trace("prefill", il, n, false);
    } else {
#if defined(__MUSA_BUILD__)
        if (blk40_ring == 0 && hot_k && hot_v && saw() && dim == 256 && heads == kv * 8) {
            if (!q_rotated) herd::saw4::rotate_query_h128(q, int(hq), n, e->st_);
            const bool try_ph128_dec = (out_ph128_done != nullptr && row == 0 && !batch &&
                                        q4_can_perhead128_wo(e, b, n));
            bool ph_done = false;
            herd::saw4::attend_saw4_hot_tail_musa(
                q, c.k, c.ks, v, c.vs, hot_k, hot_v, out, heads, kv, pos, n, false,
                e->attn_scale_, e->st_, e->score_, int(e->score_floats_ / heads), at, room, false,
                try_ph128_dec ? e->qg_ : nullptr, try_ph128_dec ? e->q8_ : nullptr,
                try_ph128_dec ? &ph_done : nullptr);
            if (ph_done) {
                herd_imma_arm_pending_perhead128(e->att_, e->q8_, int(b.wo.n_in), n, e->st_);
                *out_ph128_done = true;
            }
            q4trace("decode", il, n, false, batch);
            return;
        }
#endif
        decode(q, c, pos, n, false, at, room, out, dim, heads, kv, e->attn_scale_, e->st_,
               e->score_, int(e->score_floats_ / heads), false, q_rotated, blk40_win, blk40_ring);
        q4trace("decode", il, n, false, batch);
    }
}

size_t q4_row_floats(const Qwen4* e, int m, int keys) {
    const size_t heads = size_t(e->n_head_);
    if (saw() && e->n_head_ == e->n_kv_ * 8)
        return size_t(m) * heads * herd::turbo3::saw_record_floats(keys);
    const size_t records = size_t(m) * heads * size_t(herd::turbo3::split_record_floats(keys));
    if (keys > 4096) return records;
    int splits = (keys + 127) / 128;
    if (splits < 1) splits = 1;
    if (splits > 8) splits = 8;
    const size_t fast = size_t(2) * size_t(m) * heads * size_t(keys) +
                        size_t(m) * heads * size_t(splits * 258);
    return fast > records ? fast : records;
}

int causal_rows(const Engine::Row* rows, int first, int count) {
    int end = first + 1;
    while (end < count && end - first < 4 && rows[end].seq == rows[first].seq &&
           rows[end].pos == rows[first].pos + (end - first)) ++end;
    return end - first;
}

void saw_rooms(Engine& e, herd::turbo3::Turbo3SeqsRow& row, int width) {
    row.keys = e.room(1);
    if (width > 1) {
        const int last = e.room(width);
        if (last != row.keys) {
            row.second_room = last;
            row.room_change = int(row.keys - e.pos_);
        }
    }
}

void seal_qwen4_slots_cuda(Qwen4* e, const int* seqs, const int64_t* ends, int n_seqs) {
    if (!providers[1] || !q4compressed(e) || e->n_kv_ != 2 || (e->recording_ && !e->direct_) || n_seqs <= 0) return;
    auto cfg = bh::q4_hachi_cfg();
    if (!cfg.enabled) return;
    int previous_device = 0;
    ck(cudaGetDevice(&previous_device), "HachiWare Qwen4 seal query device");
    struct RestoreDevice {
        int device;
        ~RestoreDevice() { (void)cudaSetDevice(device); }
    } restore{previous_device};
    if (previous_device != e->device_) ck(cudaSetDevice(e->device_), "HachiWare Qwen4 seal device");
    const bh::qh::RoPEParams rope =
        (e->n_rot_ > 0 && e->n_rot_ <= e->head_dim_ && (e->n_rot_ % 2 == 0) &&
         e->theta_scale_ > 0.0f && e->theta_scale_ < 1.0f)
            ? bh::qh::RoPEParams{e->n_rot_, e->theta_scale_}
            : bh::qh::RoPEParams{};

    auto& state = bh::states()[e];
    if (!state.q4_proj) state.q4_proj = std::make_unique<bh::qh::SealProjectionStreams>();
    struct Candidate {
        bh::Slot* slot;
        const void* k_ptr;
    };
    struct SlotJob {
        int seq;
        int64_t seal_end;
        std::vector<Candidate> candidates;
        std::vector<bh::qh::SealInput> inputs;
    };
    std::vector<SlotJob> work;
    work.reserve(size_t(n_seqs));
    for (int s = 0; s < n_seqs; ++s) {
        const int seq = seqs[s];
        const int64_t seal_end = ends[s];
        if (seal_end < cfg.min_seal_keys || !bh::images(*e, unsigned(seq)).empty()) continue;
        SlotJob job{seq, seal_end, {}, {}};
        for (int il = 0; il < int(e->blocks_.size()); ++il) {
            const auto& b = e->blocks_[size_t(il)];
            if (il >= e->n_layer_ || !e->runs(il) || b.gdn) continue;
            if (b.idx_block > 0 && seal_end > e->qsa_dense_limit(b.idx_block)) continue;
            const auto c = q4cache(e, b, seq);
            if (!c.k || !c.v) continue;
            const auto info = visit(e, Model::qwen4, seq, il, 0, il);
            auto& slot = state.slots[bh::slot_key(info)];
            if (slot.qwen_keys != c.k) {
                slot.qwen_keys = c.k;
                slot.qwen_index.reset();
                slot.qwen_bank.reset();
                slot.obs_count = 0;
                slot.obs_start = slot.obs_end = -1;
            }
            if (slot.qwen_bank.sealed && seal_end < slot.qwen_bank.seal_end)
                slot.qwen_bank.reset();
            if (slot.qwen_bank.sealed) continue;
            const bool use_cached = slot.obs_count > 0 && slot.obs_end <= seal_end;
            const float* obs_q = use_cached ? static_cast<const float*>(slot.obs_q.data) : nullptr;
            const int obs_n = use_cached ? slot.obs_count : 0;
            const int obs_start = use_cached ? int(slot.obs_start) : -1;
#if defined(__MUSA_BUILD__)
            q4_flush_hot_tail_layer(e, b, il, seq, seal_end);
#endif
            job.inputs.push_back({&slot.qwen_bank, static_cast<const int8_t*>(c.k), c.ks,
                                  reinterpret_cast<const uint8_t*>(c.v), c.vs,
                                  rope, obs_q, obs_n, obs_start});
            job.candidates.push_back({&slot, c.k});
        }
        if (!job.inputs.empty()) work.push_back(std::move(job));
    }
    if (work.empty()) return;

    std::vector<bh::qh::SealSlot> slots;
    slots.reserve(work.size());
    for (auto& job : work) slots.push_back({job.inputs.data(), job.inputs.size(), job.seal_end});

    bool sealed_any = false;
    auto retire = [&](size_t i, size_t) {
        auto& job = work[i];
        for (size_t j = 0; j < job.inputs.size(); ++j) {
            if (!job.inputs[j].succeeded) continue;
            sealed_any = true;
            auto* slot = job.candidates[j].slot;
            slot->obs_q.~Buffer();
            new (&slot->obs_q) bh::Buffer{};
            slot->obs_count = 0;
            slot->obs_start = slot->obs_end = -1;
        }
    };
    bh::qh::seal_cohort(slots.data(), slots.size(), e->head_dim_, e->n_kv_, bh::codec(layout), cfg, e->st_,
                        e->n_head_, e->attn_scale_,
                        [](void* ctx, size_t i, size_t bytes) {
                            (*static_cast<decltype(retire)*>(ctx))(i, bytes);
                        },
                        &retire, e->score_, e->score_floats_, state.q4_proj.get(), /*use_vmm=*/false);
    if (sealed_any) {
        ++state.graph_epoch;
        if (e->opt_.batch != 0) state.q4_sealed_recordings_stale = true;
        else if (e->opt_.graphs) {
            e->drop_recordings();
            e->trim_step_graphs(0, true);
        }
    }
}

void q4rows(Qwen4* e, Qwen4::Block& b, int il, int n) {
#if defined(__MUSA_BUILD__)
    if (n > 0 && q4_hot_tail_has(e)) {
        for (int i = 0; i < n; ) {
            const auto& r = e->rows_of_[i];
            int m_slot = 1;
            while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
            if (!(e->recording_ && !e->direct_)) {
                q4_hot_tail_prepare_batch_seq_one(e, r.seq, r.pos);
            } else {
                q4_hot_tail_set_state(e, r.seq, kHotTailColdAhead);
            }
            i += m_slot;
        }
    }
#endif
    if (providers[1] && !bh::q4_batch_attn_graph && !(e->recording_ && !e->direct_) && n > 0 &&
        il < e->n_layer_ && q4_blk40_ring_rows(e, il) == 0) {
        const int64_t min_keys = bh::q4_hachi_cfg().min_seal_keys;
        auto& state = bh::states()[e];
        std::vector<int> seal_seqs;
        std::vector<int64_t> seal_ends;
        for (int i = 0; i < n; ++i) {
            const auto& r = e->rows_of_[i];
            if (r.pos < min_keys) continue;
            if (b.idx_block > 0 && r.pos > e->qsa_dense_limit(b.idx_block)) continue;
            if (std::find(seal_seqs.begin(), seal_seqs.end(), r.seq) != seal_seqs.end()) continue;
            const auto info = visit(e, Model::qwen4, r.seq, il, 0, il);
            if (auto sit = state.slots.find(bh::slot_key(info)); sit != state.slots.end() &&
                sit->second.qwen_bank.sealed && r.pos >= sit->second.qwen_bank.seal_end)
                continue;
            seal_seqs.push_back(r.seq);
            seal_ends.push_back(r.pos);
        }
        if (!seal_seqs.empty()) seal_qwen4_slots_cuda(e, seal_seqs.data(), seal_ends.data(), int(seal_seqs.size()));
    }
    const auto* at = e->at_;
    const int dim = e->head_dim_, width = dim * e->n_kv_;
    const size_t kv = size_t(width), hq = size_t(e->n_head_) * size_t(dim);
    const float scale = e->attn_scale_;
    // Wave M9-C1: Compute pure-CPU any_sparse / row_sparse / pair_only BEFORE lin_mixed
    // so dense batches skip 10 layers of idx_q_proj (-10.5 MB/beat, 0 ULP change).
    bool any_sparse = false;
    bool all_sparse = false;
    bool row_sparse[RowCaches::kMax]{};
    const auto row_room = [&](int64_t pos, int m) {
        const auto bound = std::exchange(e->pos_, pos);
        const int room = e->room(m);
        e->pos_ = bound;
        return room;
    };
    const int blk40_ring = q4_blk40_ring_rows(e, il);
    const int blk40_win = q4_blk40_window_rows(e, il);
    const int64_t ring_mask = blk40_ring > 0 ? int64_t(blk40_ring - 1) : 0;
    const bool has_idx = q4_block_has_idx(e, b, il);
    const int idx_fmt = int(q4_idx_pool_fmt(e));
    bool pair_only = n <= Q4IdxSeqs::kMax;
    if (has_idx) {
        for (int i = 0; i < n;) {
            const auto& r = e->rows_of_[i];
            int m_slot = 1;
            while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
            if (m_slot > 2) pair_only = false;
            bool slot_sparse = false;
            for (int j = 0; j < m_slot && !slot_sparse; j += 2) {
                const int m = std::min(2, m_slot - j);
                slot_sparse = row_room(r.pos + j, m) > e->qsa_dense_limit(b.idx_block);
            }
            if (slot_sparse) {
                any_sparse = true;
                if (i + m_slot <= RowCaches::kMax) {
                    for (int r_idx = i; r_idx < i + m_slot; ++r_idx) row_sparse[r_idx] = true;
                }
            }
            i += m_slot;
        }
        if (any_sparse && n > 0 && n <= RowCaches::kMax) {
            all_sparse = true;
            for (int r_idx = 0; r_idx < n; ++r_idx) {
                if (!row_sparse[r_idx]) { all_sparse = false; break; }
            }
        }
    }
    // Wave X31-B: Lightweight uncaptured HERD_MUSA_PROFILE_QSA=1 breakdown (lin / prep / attend / wo).
    // RAII destroys every created event on any return path; graph capture creates zero events.
    struct QsaProf {
        cudaEvent_t ev[5]{};
        cudaStream_t st = nullptr;
        bool created = false;
        bool active = false;
        bool reported = false;
        ~QsaProf() {
            if (created) {
                for (int i = 0; i < 5; ++i) {
                    if (ev[i]) cudaEventDestroy(ev[i]);
                }
            }
        }
        void init(cudaStream_t stream, int rows) {
            const char* env = herd::env_str("HERD_MUSA_PROFILE_QSA");
            if (!env || !(env[0] == '1' && env[1] == '\0') || rows < 2) return;
            static int prof_qsa_cnt = 0;
            if (prof_qsa_cnt >= 25) return;
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess ||
                cap != cudaStreamCaptureStatusNone) {
                return;
            }
            for (int i = 0; i < 5; ++i) {
                if (cudaEventCreate(&ev[i]) != cudaSuccess) {
                    for (int j = 0; j < i; ++j) {
                        if (ev[j]) cudaEventDestroy(ev[j]);
                    }
                    return;
                }
            }
            st = stream;
            ++prof_qsa_cnt;
            created = true;
            active = true;
        }
        void mark(int idx) {
            if (active) cudaEventRecord(ev[idx], st);
        }
        void finish(int il_v, int n_v, bool sparse_v, bool ph128_v) {
            if (!active || reported) return;
            reported = true;
            cudaEventSynchronize(ev[4]);
            float lin_ms = 0.0f, prep_ms = 0.0f, attend_ms = 0.0f, wo_ms = 0.0f, tot_ms = 0.0f;
            cudaEventElapsedTime(&lin_ms, ev[0], ev[1]);
            cudaEventElapsedTime(&prep_ms, ev[1], ev[2]);
            cudaEventElapsedTime(&attend_ms, ev[2], ev[3]);
            cudaEventElapsedTime(&wo_ms, ev[3], ev[4]);
            cudaEventElapsedTime(&tot_ms, ev[0], ev[4]);
            std::fprintf(stderr,
                         "[herd-prof-qsa] il=%d n=%d sparse=%d ph128=%d: tot=%.3fms (lin=%.3f prep=%.3f attend=%.3f wo=%.3f)\n",
                         il_v, n_v, sparse_v ? 1 : 0, ph128_v ? 1 : 0,
                         tot_ms, lin_ms, prep_ms, attend_ms, wo_ms);
        }
    };
    QsaProf qprof;
    qprof.init(static_cast<cudaStream_t>(e->st_), n);
    qprof.mark(0);
    bool rows_idx_done = false;
    bool rows_qkv_done = false;
    if (has_idx) {
        if (any_sparse) {
            const Dev* w5[]{&b.wq, &b.wk, &b.wv, &b.idx_q_proj, &b.idx_k_proj};
            float* y5[]{e->qg_, e->kraw_, e->v_, e->idx_qraw_, e->idx_kraw_};
            if (e->lin_mixed(w5, y5, 5, n)) rows_idx_done = rows_qkv_done = true;
        } else {
            const Dev* w4[]{&b.wq, &b.wk, &b.wv, &b.idx_k_proj};
            float* y4[]{e->qg_, e->kraw_, e->v_, e->idx_kraw_};
            if (e->lin_mixed(w4, y4, 4, n)) rows_idx_done = rows_qkv_done = true;
        }
    }
    if (!rows_qkv_done) {
        const Dev* w3[]{&b.wq, &b.wk, &b.wv};
        float* y3[]{e->qg_, e->kraw_, e->v_};
        rows_qkv_done = e->lin_mixed(w3, y3, 3, n);
    }
    if (!rows_qkv_done) {
        e->lin(b.wq, e->xn_, e->qg_, n, e->xq_);
        e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, n, e->xq_);
    }
    if (has_idx && !rows_idx_done) {
        if (any_sparse) {
            e->lin_pair(b.idx_q_proj, b.idx_k_proj, e->xn_, e->idx_qraw_, e->idx_kraw_, n, nullptr);
        } else {
            e->lin(b.idx_k_proj, e->xn_, e->idx_kraw_, n, nullptr);
        }
    }
    qprof.mark(1);
    auto emit_idx_q_rows = [&]() {
        if (has_idx && any_sparse) {
            head_norm_rope_rows(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,
                                e->idx_heads_, e->n_rot_, e->theta_scale_, n, e->rms_eps_, e->st_,
                                e->sections_, at + 1);
        }
    };
#if !defined(__MUSA_BUILD__)
    emit_idx_q_rows();
#endif
#if defined(__MUSA_BUILD__)
    constexpr bool qsa_5in1_on = true;
    if (q4_fp16_kv_active(e)) {
        const size_t score_floats = e->score_floats_;
        size_t score_need = 0;
        int dense_rows = 0;
        if (at && n <= herd::qsa_fp16::Fp16RowCaches::kMax) {
            for (int i = 0, m; i < n; i += m) {
                const auto& r = e->rows_of_[i];
                m = causal_rows(e->rows_of_, i, n);
                if (row_sparse[i]) continue;
                dense_rows += m;
                const int sized = row_room(r.pos, m);
                const int sp = herd::qsa_fp16::calc_fp16_splits(std::max(1, sized), herd::qsa_fp16::kFp16MaxSplits);
                score_need += size_t(m) * size_t(e->n_head_) * size_t(sp) * size_t(herd::qsa_fp16::kFp16RecordFloats);
            }
        }
        const bool use_fp16_prep_rows = qsa_5in1_on && pair_only && at &&
            n >= 1 && n <= herd::qsa_fp16::Fp16RowCaches::kMax &&
            dim == 256 && q4_prep5in1_heads_ok(e->n_head_, e->n_kv_) &&
            (b.idx_block <= 0 || (e->idx_dim_ == 128 && b.idx_block <= 31));
        herd::qsa_fp16::Fp16RowCaches fkc{}, fvc{};
        for (int r = 0; r < n && r < herd::qsa_fp16::Fp16RowCaches::kMax; ++r) {
            const auto c = q4cache(e, b, e->rows_of_[r].seq);
            fkc.ptr[r] = reinterpret_cast<uint16_t*>(c.k);
            fvc.ptr[r] = reinterpret_cast<uint16_t*>(c.v);
        }
        if (use_fp16_prep_rows) {
            herd::qsa_fp16::Fp16IdxRowPtrs idx_rows{};
            if (b.idx_block > 0) {
                for (int r = 0; r < n; ++r) {
                    const int seq = e->rows_of_[r].seq;
                    idx_rows.raw_ring[r] = static_cast<float*>(e->seq_buf(seq, b.idx_raw_ring));
                    idx_rows.pool[r] = static_cast<float*>(e->seq_buf(seq, b.idx_pool));
                }
            }
            const bool fuse_idx_q = (b.idx_block > 0 && any_sparse && e->idx_dim_ == 128 && e->idx_heads_ > 0);
            herd::qsa_fp16::q4_prep_fp16_rows_host_musa(
                e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
                fkc, fvc,
                b.idx_block > 0 ? e->idx_kraw_ : nullptr,
                b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr,
                idx_rows, b.idx_block, e->n_rot_, e->theta_scale_, e->rms_eps_, n, at, e->st_,
                e->n_head_, e->n_kv_,
                fuse_idx_q ? e->idx_qraw_ : nullptr,
                fuse_idx_q ? fp(b.idx_q_norm) : nullptr,
                fuse_idx_q ? e->idx_q_ : nullptr,
                fuse_idx_q ? e->idx_heads_ : 0);
            if (!fuse_idx_q) emit_idx_q_rows();
        } else {
            emit_idx_q_rows();
            if (b.idx_block > 0) {
                if (pair_only) {
                    Q4IdxSeqs seqs{};
                    for (int i = 0; i < n; ++i) {
                        const int seq = e->rows_of_[i].seq;
                        seqs.raw_ring[i] = static_cast<float*>(e->seq_buf(seq, b.idx_raw_ring));
                        seqs.pool[i] = static_cast<float*>(e->seq_buf(seq, b.idx_pool));
                    }
                    q4_idx_store_pool_seqs(e->idx_kraw_, fp(b.idx_k_norm), seqs, at, e->idx_dim_, b.idx_block,
                                           e->n_rot_, e->theta_scale_, e->sections_, n, e->rms_eps_, e->st_);
                } else {
                    for (int i = 0; i < n;) {
                        const auto& r = e->rows_of_[i];
                        int m_slot = 1;
                        while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
                        if (auto* pool = static_cast<float*>(e->seq_buf(r.seq, b.idx_pool)))
                            q4_idx_store_pool(e->idx_kraw_ + size_t(i) * size_t(e->idx_dim_), fp(b.idx_k_norm),
                                static_cast<float*>(e->seq_buf(r.seq, b.idx_raw_ring)), pool,
                                e->idx_dim_, b.idx_block, e->n_rot_, e->theta_scale_, e->sections_,
                                r.pos, 0, m_slot, e->rms_eps_, e->st_, at + 2 * i);
                        i += m_slot;
                    }
                }
            }
            head_norm_rope_rows(e->qg_, 2 * dim, fp(b.q_norm), e->q_, dim, e->n_head_,
                                e->n_rot_, e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, at + 1);
            head_norm_rope_rows(e->kraw_, dim, fp(b.k_norm), e->k_, dim, e->n_kv_,
                                e->n_rot_, e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, at + 1);
            if (at && n <= herd::qsa_fp16::Fp16RowCaches::kMax) {
                herd::qsa_fp16::store_fp16_rows_musa(e->k_, e->v_, fkc, fvc, int(kv), n, at, e->st_);
            } else {
                for (int i = 0; i < n;) {
                    const auto& r = e->rows_of_[i];
                    int m_slot = 1;
                    while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
                    const auto c = q4cache(e, b, r.seq);
                    herd::qsa_fp16::store_fp16_musa(
                        e->k_ + size_t(i) * width, e->v_ + size_t(i) * width,
                        reinterpret_cast<uint16_t*>(c.k), reinterpret_cast<uint16_t*>(c.v),
                        width, r.pos, m_slot, at ? (at + 2 * i) : nullptr, e->st_);
                    i += m_slot;
                }
            }
        }
        qprof.mark(2);
        bool ph128_done = false;
        if (dense_rows > 0 && at && n <= herd::qsa_fp16::Fp16Seqs::kMax && score_need <= score_floats) {
            herd::qsa_fp16::Fp16Seqs fseqs{};
            float* score_at = e->score_;
            for (int i = 0, m; i < n; i += m) {
                const auto& r = e->rows_of_[i];
                m = causal_rows(e->rows_of_, i, n);
                if (row_sparse[i]) continue;
                const int64_t keep = e->pos_;
                e->pos_ = r.pos;
                const int keys1 = e->room(1);
                const int last_room = (m > 1) ? e->room(m) : keys1;
                e->pos_ = keep;
                auto& row = fseqs.row[fseqs.n++];
                row = {};
                row.q = e->q_ + size_t(i) * hq;
                row.out = e->att_ + size_t(i) * hq;
                row.k_fp16 = fkc.ptr[i];
                row.v_fp16 = fvc.ptr[i];
                row.at = at + 2 * i;
                row.keys = keys1;
                if (m > 1 && last_room != keys1) {
                    row.second_room = last_room;
                    row.room_change = int(keys1 - r.pos);
                }
                row.tokens = m;
                row.row_base = i;
                const int sp = herd::qsa_fp16::calc_fp16_splits(
                    std::max(1, row.max_room()), herd::qsa_fp16::kFp16MaxSplits);
                const size_t stride = size_t(m) * size_t(sp) * size_t(herd::qsa_fp16::kFp16RecordFloats);
                row.score = score_at;
                row.score_stride = int(stride);
                score_at += size_t(e->n_head_) * stride;
            }
            if (fseqs.n) {
                const bool use_ph128 = (!any_sparse && dense_rows == n && q4_can_perhead128_wo(e, b, n));
                herd::qsa_fp16::attend_fp16_seqs_musa(
                    fseqs, e->n_head_, e->n_kv_, scale, e->st_,
                    use_ph128 ? e->qg_ : nullptr,
                    use_ph128 ? e->q8_ : nullptr,
                    use_ph128 ? n : 0,
                    use_ph128 ? &ph128_done : nullptr);
                if (ph128_done) {
                    herd_imma_arm_pending_perhead128(e->att_, e->q8_, int(b.wo.n_in), n, e->st_);
                }
            }
            if (any_sparse) {
                for (int i = 0; i < n;) {
                    const auto& r = e->rows_of_[i];
                    int m_slot = 1;
                    while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
                    if (row_sparse[i]) {
                        auto* pool = b.idx_block > 0 ? static_cast<float*>(e->seq_buf(r.seq, b.idx_pool)) : nullptr;
                        const auto c = q4cache(e, b, r.seq);
                        for (int j = 0; j < m_slot; j += 3) {
                            const int row_i = i + j;
                            const int m = std::min(3, m_slot - j);
                            const auto* ai = at + 2 * row_i;
                            const int room = row_room(r.pos + j, m);
                            q4apply(e, b, c, r.seq, il, row_i, r.pos + j, m, ai, room, pool,
                                    pool && room > e->qsa_dense_limit(b.idx_block), true, false);
                        }
                    }
                    i += m_slot;
                }
            }
        } else {
            for (int i = 0; i < n;) {
                const auto& r = e->rows_of_[i];
                int m_slot = 1;
                while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
                auto* pool = b.idx_block > 0 ? static_cast<float*>(e->seq_buf(r.seq, b.idx_pool)) : nullptr;
                const auto c = q4cache(e, b, r.seq);
                for (int j = 0; j < m_slot; j += 3) {
                    const int row_i = i + j;
                    const int m = std::min(3, m_slot - j);
                    const auto* ai = at ? (at + 2 * row_i) : nullptr;
                    const int room = row_room(r.pos + j, m);
                    q4apply(e, b, c, r.seq, il, row_i, r.pos + j, m, ai, room, pool,
                            pool && room > e->qsa_dense_limit(b.idx_block), true, false);
                }
                i += m_slot;
            }
        }
        qprof.mark(3);
        if (ph128_done) e->lin(b.wo, e->att_, e->ao_, n);
        else q4project_out(e, b, n);
        qprof.mark(4);
        qprof.finish(il, n, any_sparse, ph128_done);
        if (n > 1) q4trace("fp16-rows-decode", il, n, b.idx_block > 0, true);
        return;
    }
    emit_idx_q_rows();
    auto batched_sparse_saw4_ready = [&]() -> bool {
        if (!all_sparse || blk40_ring != 0 || !saw() || !pair_only || !at || n < 1 || n > 8 ||
            dim != 256 || !q4_prep5in1_heads_ok(e->n_head_, e->n_kv_) ||
            !has_idx || b.idx_block <= 0 || b.idx_block > 31 || e->idx_dim_ != 128 ||
            !e->qsa_sel_ids_ || !e->qsa_sel_count_ || e->qsa_sel_cap_ <= 0) {
            return false;
        }
        const int sel_splits = herd::turbo3::saw_split_count(e->qsa_sel_cap_);
        const size_t att_score_need = size_t(n) * size_t(e->n_head_) * size_t(sel_splits * 258);
        if (att_score_need > e->score_floats_) return false;
        size_t qsa_score_need = 0;
        int n_slots = 0;
        for (int i = 0; i < n;) {
            if (n_slots >= herd::saw4::Q4QsaScoreSeqs::kMax) return false;
            const auto& r = e->rows_of_[i];
            int m_slot = 1;
            while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
            if (!e->seq_buf(r.seq, b.idx_pool)) return false;
            const int room = row_room(r.pos, m_slot);
            const int max_blocks = std::max(1, room / b.idx_block);
            qsa_score_need += size_t(m_slot) * size_t(max_blocks);
            if (qsa_score_need > e->score_floats_) return false;
            ++n_slots;
            i += m_slot;
        }
        return n_slots > 0;
    };
    const bool sparse_batched_ok = batched_sparse_saw4_ready();

    auto dispatch_batched_sparse_saw4_attend = [&]() -> bool {
        if (!sparse_batched_ok) return false;
        const size_t iq = size_t(e->idx_heads_) * size_t(e->idx_dim_);
        const int sel_cap = e->qsa_sel_cap_;
        const int sel_splits = herd::turbo3::saw_split_count(sel_cap);
        const int sel_stride = sel_splits * 258;

        herd::saw4::Q4QsaScoreSeqs score_seqs{};
        herd::saw4::Q4QsaTopkSeqs topk_seqs{};
        herd::turbo3::Saw4SelectedSeqs att_seqs{};
        size_t qsa_score_off = 0;
        size_t att_score_off = 0;
        const bool try_ph128 = q4_can_perhead128_wo(e, b, n);

        for (int i = 0; i < n;) {
            if (score_seqs.n >= herd::saw4::Q4QsaScoreSeqs::kMax) return false;
            const auto& r = e->rows_of_[i];
            int m_slot = 1;
            while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
            auto* pool = e->seq_buf(r.seq, b.idx_pool);
            if (!pool) return false;
            const auto c = q4cache(e, b, r.seq);
            const int room = row_room(r.pos, m_slot);
            const int max_blocks = std::max(1, room / b.idx_block);
            const size_t slot_score_floats = size_t(m_slot) * size_t(max_blocks);
            if (qsa_score_off + slot_score_floats > e->score_floats_) return false;

            const int s_idx = score_seqs.n++;
            auto& sc_r = score_seqs.row[s_idx];
            sc_r.idx_q = e->idx_q_ + size_t(i) * iq;
            sc_r.idx_pool = pool;
            sc_r.score = e->score_ + qsa_score_off;
            sc_r.at = at + 2 * i;
            sc_r.pos = r.pos;
            sc_r.rows = m_slot;
            sc_r.score_stride = max_blocks;
            sc_r.max_blocks = max_blocks;

            auto& tk_r = topk_seqs.row[s_idx];
            tk_r.score = e->score_ + qsa_score_off;
            tk_r.sel_ids = e->qsa_sel_ids_ + size_t(i) * size_t(sel_cap);
            tk_r.sel_count = e->qsa_sel_count_ + i;
            tk_r.at = at + 2 * i;
            tk_r.pos = r.pos;
            tk_r.rows = m_slot;
            tk_r.score_stride = max_blocks;
            tk_r.sel_cap = sel_cap;

            auto& at_r = att_seqs.row[s_idx];
            at_r.q = e->q_ + size_t(i) * hq;
            at_r.out = e->att_ + size_t(i) * hq;
            at_r.k_codes = c.k;
            at_r.k_scales = c.ks;
            at_r.v_blocks = reinterpret_cast<const uint8_t*>(c.v);
            at_r.v_scales = c.vs;
            at_r.ids = e->qsa_sel_ids_ + size_t(i) * size_t(sel_cap);
            at_r.counts = e->qsa_sel_count_ + i;
            at_r.score = e->score_ + att_score_off;
            at_r.qg_gate = try_ph128 ? (e->qg_ + size_t(i) * size_t(e->n_head_) * 512u) : nullptr;
            at_r.capacity = sel_cap;
            at_r.tokens = m_slot;
            at_r.score_stride = sel_stride;
            at_r.row_base = i;

            qsa_score_off += slot_score_floats;
            att_score_off += size_t(m_slot) * size_t(e->n_head_) * size_t(sel_stride);
            i += m_slot;
        }
        topk_seqs.n = score_seqs.n;
        att_seqs.n = score_seqs.n;

        herd::saw4::q4_qsa_score_seqs_musa(
            score_seqs, e->idx_heads_, e->idx_dim_, b.idx_block, idx_fmt, e->st_);
        herd::saw4::q4_qsa_topk_seqs_musa(
            topk_seqs, e->qsa_top_blocks(b.idx_block), b.idx_block, e->st_);
        bool ph128_done = false;
        herd::turbo3::attend_saw4_selected_seqs_musa(
            att_seqs, e->n_head_, e->n_kv_, scale, e->st_,
            try_ph128 ? e->q8_ : nullptr, try_ph128 ? n : 0,
            try_ph128 ? &ph128_done : nullptr);
        if (ph128_done) {
            herd_imma_arm_pending_perhead128(e->att_, e->q8_, int(b.wo.n_in), n, e->st_);
            e->lin(b.wo, e->att_, e->ao_, n);
        } else {
            q4project_out(e, b, n);
        }
        if (n > 1) q4trace("rows-sparse-decode", il, n, true, true);
        return true;
    };

    if (bh::q4_batch_attn_graph && qsa_5in1_on && sparse_batched_ok &&
        bh::q4_batch_attn_graph->launch[size_t(il)].all_sparse) {
        const auto& graph = *bh::q4_batch_attn_graph;
        const auto& shape = graph.launch[size_t(il)];
        const auto* plan = graph.device + shape.plan_index;
        herd::saw4::Q4IdxRowPtrs idx_rows{};
        for (int i = 0; i < n; ++i) {
            const int seq = e->rows_of_[i].seq;
            idx_rows.raw_ring[i] = static_cast<float*>(e->seq_buf(seq, b.idx_raw_ring));
            idx_rows.pool[i] = static_cast<float*>(e->seq_buf(seq, b.idx_pool));
        }
        herd::saw4::q4_prep_5in1_rows_device_musa(
            e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
            &plan->k, &plan->v,
            e->idx_kraw_, fp(b.idx_k_norm),
            idx_rows, b.idx_block, e->n_rot_, e->theta_scale_, e->rms_eps_, n, at, e->st_,
            e->n_head_, e->n_kv_, idx_fmt, ring_mask);
        if (dispatch_batched_sparse_saw4_attend()) return;
    }

    const bool use_qsa_5in1_rows = qsa_5in1_on && !any_sparse && bh::q4_batch_attn_graph &&
        pair_only && saw() && at && n >= 1 && n <= 8 &&
        dim == 256 && q4_prep5in1_heads_ok(e->n_head_, e->n_kv_) &&
        (b.idx_block <= 0 || (e->idx_dim_ == 128 && b.idx_block <= 31));
    if (use_qsa_5in1_rows) {
        const auto& graph = *bh::q4_batch_attn_graph;
        const auto& shape = graph.launch[size_t(il)];
        const auto* plan = graph.device + shape.plan_index;
        herd::saw4::Q4IdxRowPtrs idx_rows{};
        if (has_idx) {
            for (int i = 0; i < n; ++i) {
                const int seq = e->rows_of_[i].seq;
                idx_rows.raw_ring[i] = static_cast<float*>(e->seq_buf(seq, b.idx_raw_ring));
                idx_rows.pool[i] = static_cast<float*>(e->seq_buf(seq, b.idx_pool));
            }
        }
        herd::saw4::q4_prep_5in1_rows_device_musa(
            e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
            &plan->k, &plan->v,
            has_idx ? e->idx_kraw_ : nullptr,
            has_idx ? fp(b.idx_k_norm) : nullptr,
            idx_rows, has_idx ? b.idx_block : 0, e->n_rot_, e->theta_scale_, e->rms_eps_, n, at, e->st_,
            e->n_head_, e->n_kv_, idx_fmt, ring_mask);
        if (shape.dense_splits)
            herd::turbo3::attend_saw4_device(plan->dense, graph.slots, std::min(4, n - graph.slots + 1),
                                             shape.dense_splits, e->n_kv_, scale, e->st_);
        if (shape.compact.splits[0] || shape.compact.splits[1] || shape.compact.splits[2]) {
            herd::hachi::decode_slots_device(&plan->compact, shape.compact_queries, shape.compact, scale, e->st_);
            if (herd::seam_trace_enabled())
                bh::trace("HachiWare", visit(e, Model::qwen4, e->rows_of_[0].seq, il, 0, il));
        }
        q4project_out(e, b, n);
        if (n > 1) q4trace("rows-decode", il, n, b.idx_block > 0, true);
        return;
    }
#endif
    const size_t score_floats = e->score_floats_;
    size_t score_need = 0, max_slice = 0;
    int dense_rows = 0, overflow_row = -1;
    const bh::qh::LayerState* seals[RowCaches::kMax]{};
    bool any_images = false;
    auto* state_ptr = providers[1] ? &bh::states()[e] : nullptr;
    if (at && n <= RowCaches::kMax) {
        for (int i = 0, m; i < n; i += m) {
            const auto& r = e->rows_of_[i];
            m = causal_rows(e->rows_of_, i, n);
            if (row_sparse[i]) continue;
            dense_rows += m;
            const int sized = row_room(r.pos, m);
            const int eff_sized = blk40_win > 0 ? std::min(sized, blk40_win) : sized;
            const bool has_img = !bh::images(*e, unsigned(r.seq)).empty();
            if (has_img) any_images = true;
            const bh::qh::LayerState* bank = nullptr;
            if (blk40_ring == 0 && state_ptr && !has_img) {
                const auto info = visit(e, Model::qwen4, r.seq, il, 0, il);
                if (auto sit = state_ptr->slots.find(bh::slot_key(info)); sit != state_ptr->slots.end() &&
                    sit->second.qwen_bank.sealed)
                    bank = &sit->second.qwen_bank;
            }
            if (bank) {
                seals[i] = bank;
            } else {
                const size_t cells = q4_row_floats(e, m, eff_sized);
                score_need += cells;
                if (cells > max_slice) { max_slice = cells; overflow_row = i; }
            }
        }
    }
    const size_t row_stride = max_slice / size_t(e->n_head_);
    const size_t tail_heads = (saw() && state_ptr && row_stride && score_need > score_floats)
        ? (score_need - score_floats + row_stride - 1) / row_stride : 0;
    const bool overflow = saw() && state_ptr && state_ptr->q4_overflow_score &&
                          tail_heads <= size_t(e->n_head_) && tail_heads * row_stride <= state_ptr->q4_overflow_floats;

#if defined(__MUSA_BUILD__)
    herd::saw4::RowCaches host_skc{}, host_svc{};
    // Wave M9-C2: Non-graph q4rows (B=2/4/8 packed MTP / BGEN) 0-LMEM 5-in-1 prep fusion.
    // Strictly gated to guaranteed dense batched SAW4 path (dense_rows == n && !any_images &&
    // (score_need <= score_floats || overflow)) so we NEVER fall into per-row fallback.
    const bool dense_5in1_ready = (!any_sparse && dense_rows == n && (score_need <= score_floats || overflow));
    const bool sparse_5in1_ready = sparse_batched_ok;
    const bool use_qsa_5in1_rows_host = !bh::q4_batch_attn_graph && qsa_5in1_on &&
        (dense_5in1_ready || sparse_5in1_ready) && pair_only && saw() && at && n >= 2 && n <= 8 &&
        dim == 256 && q4_prep5in1_heads_ok(e->n_head_, e->n_kv_) &&
        (b.idx_block <= 0 || (e->idx_dim_ == 128 && b.idx_block <= 31)) &&
        !any_images;
    if (use_qsa_5in1_rows_host) {
        herd::saw4::Q4IdxRowPtrs idx_rows{};
        for (int r = 0; r < n; ++r) {
            const int seq = e->rows_of_[r].seq;
            const auto c = q4cache(e, b, seq);
            host_skc.codes[r] = c.k;
            host_skc.scales[r] = c.ks;
            host_svc.codes[r] = c.v;
            host_svc.scales[r] = c.vs;
            if (has_idx) {
                idx_rows.raw_ring[r] = static_cast<float*>(e->seq_buf(seq, b.idx_raw_ring));
                idx_rows.pool[r] = static_cast<float*>(e->seq_buf(seq, b.idx_pool));
            }
        }
        herd::saw4::q4_prep_5in1_rows_host_musa(
            e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
            host_skc, host_svc,
            has_idx ? e->idx_kraw_ : nullptr,
            has_idx ? fp(b.idx_k_norm) : nullptr,
            idx_rows, has_idx ? b.idx_block : 0, e->n_rot_, e->theta_scale_, e->rms_eps_, n, at, e->st_,
            e->n_head_, e->n_kv_, idx_fmt, ring_mask);
        if (sparse_5in1_ready && dispatch_batched_sparse_saw4_attend()) return;
    }
#else
    constexpr bool use_qsa_5in1_rows_host = false;
#endif
    if (!use_qsa_5in1_rows_host && has_idx) {
        if (pair_only) {
            if (idx_fmt != 0) {
                herd::saw4::Q4IdxSeqsPtrs qseqs{};
                for (int i = 0; i < n; ++i) {
                    const int seq = e->rows_of_[i].seq;
                    qseqs.raw_ring[i] = static_cast<float*>(e->seq_buf(seq, b.idx_raw_ring));
                    qseqs.pool[i] = e->seq_buf(seq, b.idx_pool);
                }
                herd::saw4::q4_idx_store_pool_seqs_quant(e->idx_kraw_, fp(b.idx_k_norm), qseqs, at, e->idx_dim_, b.idx_block,
                                                         e->n_rot_, e->theta_scale_, e->sections_, n, e->rms_eps_, idx_fmt, e->st_);
            } else {
                Q4IdxSeqs seqs{};
                for (int i = 0; i < n; ++i) {
                    const int seq = e->rows_of_[i].seq;
                    seqs.raw_ring[i] = static_cast<float*>(e->seq_buf(seq, b.idx_raw_ring));
                    seqs.pool[i] = static_cast<float*>(e->seq_buf(seq, b.idx_pool));
                }
                q4_idx_store_pool_seqs(e->idx_kraw_, fp(b.idx_k_norm), seqs, at, e->idx_dim_, b.idx_block,
                                       e->n_rot_, e->theta_scale_, e->sections_, n, e->rms_eps_, e->st_);
            }
        } else {
            for (int i = 0; i < n;) {
                const auto& r = e->rows_of_[i];
                int m_slot = 1;
                while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
                if (auto* pool = static_cast<float*>(e->seq_buf(r.seq, b.idx_pool))) {
                    if (idx_fmt != 0) {
                        herd::saw4::q4_idx_store_pool_quant(e->idx_kraw_ + size_t(i) * size_t(e->idx_dim_), fp(b.idx_k_norm),
                            static_cast<float*>(e->seq_buf(r.seq, b.idx_raw_ring)), pool,
                            e->idx_dim_, b.idx_block, e->n_rot_, e->theta_scale_, e->sections_,
                            r.pos, 0, m_slot, e->rms_eps_, idx_fmt, e->st_, at + 2 * i);
                    } else {
                        q4_idx_store_pool(e->idx_kraw_ + size_t(i) * size_t(e->idx_dim_), fp(b.idx_k_norm),
                            static_cast<float*>(e->seq_buf(r.seq, b.idx_raw_ring)), pool,
                            e->idx_dim_, b.idx_block, e->n_rot_, e->theta_scale_, e->sections_,
                            r.pos, 0, m_slot, e->rms_eps_, e->st_, at + 2 * i);
                    }
                }
                i += m_slot;
            }
        }
    }
    if (!use_qsa_5in1_rows_host) {
        const auto norm = [&](const float* in, int stride, const Dev& nw, float* out, int d, int h) {
            head_norm_rope_rows(in, stride, fp(nw), out, d, h, e->n_rot_, e->theta_scale_, n, e->rms_eps_,
                                e->st_, e->sections_, at + 1);
        };
        norm(e->qg_, 2 * dim, b.q_norm, e->q_, dim, e->n_head_);
        norm(e->kraw_, dim, b.k_norm, e->k_, dim, e->n_kv_);
    }

    if (bh::q4_batch_attn_graph && (!any_sparse || bh::q4_batch_attn_graph->launch[size_t(il)].all_sparse)) {
        const auto& graph = *bh::q4_batch_attn_graph;
        const auto& shape = graph.launch[size_t(il)];
        const auto* plan = graph.device + shape.plan_index;
#if defined(__MUSA_BUILD__)
        herd::saw4::store_kv_rows_device(e->k_, e->v_, &plan->k, &plan->v, int(kv), n, at, e->st_, ring_mask);
#else
        herd::saw4::store_rows_device(e->k_, &plan->k, int(kv), n, at, e->st_, ring_mask);
        herd::saw4::store_rows_device(e->v_, &plan->v, int(kv), n, at, e->st_, ring_mask);
#endif
        herd::saw4::rotate_query_h128(e->q_, int(hq), n, e->st_);
#if defined(__MUSA_BUILD__)
        if (shape.all_sparse && dispatch_batched_sparse_saw4_attend()) return;
#endif
        if (shape.dense_splits)
            herd::turbo3::attend_saw4_device(plan->dense, graph.slots, std::min(4, n - graph.slots + 1),
                                             shape.dense_splits, e->n_kv_, scale, e->st_);
        if (shape.compact.splits[0] || shape.compact.splits[1] || shape.compact.splits[2]) {
            herd::hachi::decode_slots_device(&plan->compact, shape.compact_queries, shape.compact, scale, e->st_);
            if (herd::seam_trace_enabled())
                bh::trace("HachiWare", visit(e, Model::qwen4, e->rows_of_[0].seq, il, 0, il));
        }
        q4project_out(e, b, n);
        if (n > 1) q4trace("rows-decode", il, n, b.idx_block > 0, true);
        return;
    }

    if (dense_rows > 0 && !any_images && at && n <= RowCaches::kMax && (score_need <= score_floats || overflow)) {
        RowCaches keys{};
        herd::turbo3::Turbo3RowCaches vals{};
        herd::turbo4::Turbo4RowCaches keys4{};
        herd::saw4::RowCaches skc{}, svc{};
#if defined(__MUSA_BUILD__)
        if (use_qsa_5in1_rows_host) {
            skc = host_skc;
            svc = host_svc;
        } else
#endif
        {
            for (int r = 0; r < n; ++r) {
                const int seq = e->rows_of_[r].seq;
                const auto c = q4cache(e, b, seq);
                keys4.blocks[r] = c.k;
                if (saw()) {
                    skc.codes[r] = c.k;
                    skc.scales[r] = c.ks;
                    svc.codes[r] = c.v;
                    svc.scales[r] = c.vs;
                } else {
                    if (!turbo4()) {
                        keys.codes[r] = c.k;
                        keys.scales[r] = c.ks;
                    }
                    vals.blocks[r] = c.v;
                }
            }
        }
        if (!use_qsa_5in1_rows_host) {
            if (turbo4()) {
                herd::turbo4::store_key_rows(e->k_, keys4, int(kv), n, at, e->st_);
                herd::turbo4::rotate_query(e->q_, int(hq), n, e->st_);
                herd::turbo3::store_rows(e->v_, vals, int(kv), n, at, e->st_);
            } else if (saw()) {
#if defined(__MUSA_BUILD__)
                herd::saw4::store_kv_rows(e->k_, e->v_, skc, svc, int(kv), n, at, e->st_, ring_mask);
#else
                herd::saw4::store_key_rows(e->k_, skc, int(kv), n, at, e->st_, ring_mask);
                herd::saw4::store_value_rows(e->v_, svc, int(kv), n, at, e->st_, ring_mask);
#endif
                herd::saw4::rotate_query_h128(e->q_, int(hq), n, e->st_);
            } else {
                store_q8_rows(e->k_, keys, int(kv), at, n, e->st_);
                herd::turbo3::store_rows(e->v_, vals, int(kv), n, at, e->st_);
            }
        }
        herd::turbo3::Turbo3Seqs seqs{};
        bh::qh::DecodeSlot compact[RowCaches::kMax]{};
        int compact_count = 0;
        float* score_at = e->score_;
        for (int i = 0, m; i < n; i += m) {
            const auto& r = e->rows_of_[i];
            m = causal_rows(e->rows_of_, i, n);
            if (row_sparse[i]) continue;
            const int64_t keep = e->pos_;
            e->pos_ = r.pos;
            const int sized = e->room(m);
            e->pos_ = keep;
            auto& row = seals[i] ? compact[compact_count].rows : seqs.row[seqs.n++];
            row = {};
            row.q = e->q_ + size_t(i) * hq;
            row.out = e->att_ + size_t(i) * hq;
            if (turbo4()) {
                row.k_codes = static_cast<const int8_t*>(keys4.blocks[i]);
                row.k_scales = nullptr;
                row.k_turbo4 = true;
                row.codec = KvCodec::kTurbo4K3V;
            } else if (saw()) {
                row.k_codes = static_cast<const int8_t*>(skc.codes[i]);
                row.k_scales = skc.scales[i];
                row.v_scales = svc.scales[i];
                row.codec = KvCodec::kSaw4K4V;
            } else {
                row.k_codes = keys.codes[i];
                row.k_scales = keys.scales[i];
            }
            row.v_blocks = static_cast<const uint8_t*>(saw() ? svc.codes[i] : vals.blocks[i]);
            const int eff_sized = blk40_win > 0 ? std::min(sized, blk40_win) : sized;
            row.at = at + 2 * i;
            row.keys = eff_sized;
            row.window = blk40_win;
            row.ring = blk40_ring;
            if (saw() && m > 1 && blk40_ring == 0) {
                e->pos_ = r.pos;
                saw_rooms(*e, row, m);
                e->pos_ = keep;
            }
            row.tokens = m;
            if (seals[i]) {
                compact[compact_count++].seal = seals[i];
            } else {
                const size_t floats = q4_row_floats(e, m, eff_sized);
                row.score_stride = int(floats / size_t(e->n_head_));
                row.score = score_at;
                if (overflow && i == overflow_row) {
                    row.score_tail = state_ptr->q4_overflow_score;
                    row.tail_heads = int(tail_heads);
                }
                score_at += floats - size_t(row.tail_heads) * size_t(row.score_stride);
            }
        }
        if (seqs.n) herd::turbo3::attend_seqs_turbo3(seqs, dim, e->n_head_, e->n_kv_, scale, e->st_);
        if (compact_count) {
            if (!q4_prep5in1_heads_ok(e->n_head_, e->n_kv_) ||
                !bh::qh::decode_slots(compact, compact_count, e->score_, score_floats, scale, e->st_)) {
                for (int k = 0; k < compact_count; ++k) {
                    const auto& row = compact[k].rows;
                    for (int t = 0; t < row.tokens; ++t) {
                        const int room = row.room(t);
                        if (!bh::qh::decode_layer(*compact[k].seal, row.q + size_t(t) * hq, row.k_codes, row.k_scales,
                                row.v_blocks, row.v_scales, row.out + size_t(t) * hq, dim, e->n_head_, e->n_kv_,
                                0, 1, false, scale, row.at + 2 * t, room, row.codec, e->st_))
                            fail("Hachi failed to decode published batch seal");
                    }
                }
            }
            if (herd::seam_trace_enabled())
                bh::trace("HachiWare", visit(e, Model::qwen4, e->rows_of_[0].seq, il, 0, il));
        }
        if (any_sparse) {
            for (int i = 0; i < n;) {
                const auto& r = e->rows_of_[i];
                int m_slot = 1;
                while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
                if (row_sparse[i]) {
                    auto* pool = b.idx_block > 0 ? static_cast<float*>(e->seq_buf(r.seq, b.idx_pool)) : nullptr;
                    const auto c = q4cache(e, b, r.seq);
                    for (int j = 0; j < m_slot; j += 3) {
                        const int row_i = i + j;
                        const int m = std::min(3, m_slot - j);
                        const auto* ai = at + 2 * row_i;
                        const int room = row_room(r.pos + j, m);
                        store(c, e->k_ + size_t(row_i) * width, e->v_ + size_t(row_i) * width,
                              width, r.pos + j, m, ai, e->st_);
                        q4apply(e, b, c, r.seq, il, row_i, r.pos + j, m, ai, room, pool,
                                pool && room > e->qsa_dense_limit(b.idx_block), true, /*q_rotated=*/true);
                    }
                }
                i += m_slot;
            }
        }
        q4project_out(e, b, n);
        if (n > 1) q4trace("rows-decode", il, n, b.idx_block > 0, true);
        return;
    }

    for (int i = 0; i < n;) {
        const auto& r = e->rows_of_[i];
        int m_slot = 1;
        while (i + m_slot < n && e->rows_of_[i + m_slot].seq == r.seq) ++m_slot;
        auto* pool = b.idx_block > 0 ? static_cast<float*>(e->seq_buf(r.seq, b.idx_pool)) : nullptr;
        for (int j = 0; j < m_slot; j += 3) {
            const int row_i = i + j;
            const int m = std::min(3, m_slot - j);
            const auto* ai = at + 2 * row_i;
            const int room = row_room(r.pos + j, m);
            const auto c = q4cache(e, b, r.seq);
            store(c, e->k_ + size_t(row_i) * width, e->v_ + size_t(row_i) * width, width, r.pos + j, m, ai, e->st_, ring_mask);
            q4apply(e, b, c, r.seq, il, row_i, r.pos + j, m, ai, room, has_idx ? pool : nullptr,
                    has_idx && pool && room > e->qsa_dense_limit(b.idx_block), true);
        }
        i += m_slot;
    }
    q4project_out(e, b, n);
    if (n > 1) q4trace("rows-decode", il, n, b.idx_block > 0, true);
}

void (*original_q4attn)(Qwen4*, Qwen4::Block&, int, int64_t, int);
void q4attn(Qwen4* e, Qwen4::Block& b, int il, int64_t pos, int n) {
    if (!q4compressed(e)) return original_q4attn(e, b, il, pos, n);
    if (e->rows_of_) return q4rows(e, b, il, n);
    int64_t first;
    const auto* axes = e->turns(pos, n, &first);
    const auto* at = e->recording_ ? e->at_ : nullptr;
    const int room = at ? e->room(n) : 0;
    const int blk40_ring = q4_blk40_ring_rows(e, il);
    [[maybe_unused]] const int64_t ring_mask = blk40_ring > 0 ? int64_t(blk40_ring - 1) : 0;
    const bool has_idx = q4_block_has_idx(e, b, il);
    const int idx_fmt = int(q4_idx_pool_fmt(e));
    const bool sparse = has_idx && (at ? room : pos + n) > e->qsa_dense_limit(b.idx_block);
#if defined(__MUSA_BUILD__)
    constexpr bool qsa_5in1_single_on = true;
    constexpr bool qsa_sparse_fused_prep_on = true;
    const bool allow_sparse_fused =
        !sparse || (qsa_sparse_fused_prep_on && b.idx_block > 0 && b.idx_q_proj.p != nullptr &&
                    b.idx_q_norm.p != nullptr);
    bool hot_tail_prepared = false;
    // Wave M6-C + Wave CDM-13C: 1-launch zero-barrier QSA mixed3/4 projection + q4_prep_5in1 fusion via zero-coupled dlsym C ABI!
    // Eliminates 10+1 q4_prep_5in1 launches, 10+1 CDM CsFences, and all qg_[Q]/kraw_/v_/idx_kraw_ DRAM round-trips.
    // Skipped under HERD_MUSA_QSA_FP16_KV=1 (herd_imma_qsa_mixed_prep_rN is SAW4-only).
    if (!q4_fp16_kv_active(e) && blk40_ring == 0)
    if (qsa_5in1_single_on && saw() && !axes && allow_sparse_fused && (n >= 1 && n <= 3) &&
        e->head_dim_ == 256 && q4_prep5in1_heads_ok(e->n_head_, e->n_kv_) && e->xn_ &&
        (b.idx_block <= 0 || (e->idx_dim_ == 128 && b.idx_block <= 31))) {
        bool hachi_may_run = false;
        if (blk40_ring == 0 && providers[1] && bh::images(*e, e->bound()).empty()) {
            const auto& hcfg = bh::q4_hachi_cfg();
            if (hcfg.enabled && pos + n - 1 >= hcfg.min_seal_keys) {
                if (!e->recording_ || e->direct_) {
                    hachi_may_run = true;
                } else if (auto it = bh::states().find(e); it != bh::states().end()) {
                    const auto info = visit(e, Model::qwen4, e->bound(), il, 0, il);
                    if (auto sit = it->second.slots.find(bh::slot_key(info));
                        sit != it->second.slots.end() && sit->second.qwen_bank.sealed) {
                        hachi_may_run = true;
                    }
                }
            }
        }
        using QsaFusedPrepFn = bool (*)(
            const void*, float, int, int,
            const void*, float, int, int,
            const void*, float, int, int,
            const void*, float, int, int,
            const float*, float*, float*,
            const float*, const float*,
            void*, uint16_t*, void*, uint16_t*,
            const float*, float*, float*,
            int, int, float,
            long long, long long, int, float,
            const long long*, uint16_t*, uint16_t*,
            void*) noexcept;
        using QsaFusedPrepFmtFn = bool (*)(
            const void*, float, int, int,
            const void*, float, int, int,
            const void*, float, int, int,
            const void*, float, int, int,
            const float*, float*, float*,
            const float*, const float*,
            void*, uint16_t*, void*, uint16_t*,
            const float*, float*, float*,
            int, int, float,
            long long, long long, int, float,
            const long long*, uint16_t*, uint16_t*,
            void*, int) noexcept;
        static const QsaFusedPrepFn fused_qsa_prep_fn = []() noexcept -> QsaFusedPrepFn {
            const QsaFusedPrepFn weak_fn = &herd_imma_qsa_mixed_prep_rN;
            if (weak_fn) return weak_fn;
            return reinterpret_cast<QsaFusedPrepFn>(dlsym(RTLD_DEFAULT, "herd_imma_qsa_mixed_prep_rN"));
        }();
        static const QsaFusedPrepFmtFn fused_qsa_prep_fmt_fn = []() noexcept -> QsaFusedPrepFmtFn {
            const QsaFusedPrepFmtFn weak_fn = &herd_imma_qsa_mixed_prep_rN_fmt;
            if (weak_fn) return weak_fn;
            return reinterpret_cast<QsaFusedPrepFmtFn>(dlsym(RTLD_DEFAULT, "herd_imma_qsa_mixed_prep_rN_fmt"));
        }();
        const bool have_fused_fn = (idx_fmt == 0) ? (fused_qsa_prep_fn != nullptr) : (fused_qsa_prep_fmt_fn != nullptr);
        if (!hachi_may_run && have_fused_fn && b.wq.p && b.wk.p && b.wv.p &&
            (b.idx_block <= 0 || b.idx_k_proj.p)) {
            const Cache c = q4cache(e, b, e->bound());
            uint16_t *hot_k = nullptr, *hot_v = nullptr;
            q4_hot_tail_ptrs(e, il, e->bound(), hot_k, hot_v);
            if (hot_k && hot_v && !e->recording_) {
                q4_hot_tail_prepare_single_seq(e, e->bound(), pos);
                hot_tail_prepared = true;
            }
            const bool fused_ok = (idx_fmt == 0)
                ? fused_qsa_prep_fn(
                    b.wq.p, b.wq.scale, b.wq.n_in, b.wq.n_out,
                    b.wk.p, b.wk.scale, b.wk.n_in, b.wk.n_out,
                    b.wv.p, b.wv.scale, b.wv.n_in, b.wv.n_out,
                    b.idx_block > 0 ? b.idx_k_proj.p : nullptr,
                    b.idx_block > 0 ? b.idx_k_proj.scale : 1.0f,
                    b.idx_block > 0 ? b.idx_k_proj.n_in : 0,
                    b.idx_block > 0 ? b.idx_k_proj.n_out : 0,
                    e->xn_, e->qg_, e->q_,
                    fp(b.q_norm), fp(b.k_norm),
                    c.k, c.ks, c.v, c.vs,
                    b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr,
                    b.idx_block > 0 ? b.idx_raw_ring : nullptr,
                    b.idx_block > 0 ? b.idx_pool : nullptr,
                    b.idx_block, e->n_rot_, e->theta_scale_,
                    pos, first, n, e->rms_eps_, at, hot_k, hot_v, e->st_)
                : fused_qsa_prep_fmt_fn(
                    b.wq.p, b.wq.scale, b.wq.n_in, b.wq.n_out,
                    b.wk.p, b.wk.scale, b.wk.n_in, b.wk.n_out,
                    b.wv.p, b.wv.scale, b.wv.n_in, b.wv.n_out,
                    b.idx_block > 0 ? b.idx_k_proj.p : nullptr,
                    b.idx_block > 0 ? b.idx_k_proj.scale : 1.0f,
                    b.idx_block > 0 ? b.idx_k_proj.n_in : 0,
                    b.idx_block > 0 ? b.idx_k_proj.n_out : 0,
                    e->xn_, e->qg_, e->q_,
                    fp(b.q_norm), fp(b.k_norm),
                    c.k, c.ks, c.v, c.vs,
                    b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr,
                    b.idx_block > 0 ? b.idx_raw_ring : nullptr,
                    b.idx_block > 0 ? b.idx_pool : nullptr,
                    b.idx_block, e->n_rot_, e->theta_scale_,
                    pos, first, n, e->rms_eps_, at, hot_k, hot_v, e->st_, idx_fmt);
            if (fused_ok) {
                if (hot_k && hot_v && e->recording_) {
                    q4_hot_tail_set_state(e, e->bound(), kHotTailHotAhead);
                }
                if (sparse) {
                    e->lin(b.idx_q_proj, e->xn_, e->idx_qraw_, n, e->xq_);
                    head_norm_rope(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,
                                   e->idx_heads_, e->n_rot_, e->theta_scale_, first, n, e->rms_eps_,
                                   e->st_, nullptr, axes, e->sections_, at ? at + 1 : nullptr);
                }
                bool ph128_done = false;
                q4apply(e, b, c, e->bound(), il, 0, pos, n, at, room, b.idx_pool, sparse, false, true,
                        hot_k, hot_v, &ph128_done);
                if (ph128_done) e->lin(b.wo, e->att_, e->ao_, n);
                else q4project_out(e, b, n);
                return;
            }
        }
    }
#endif
    bool projected = false;
    if (has_idx) {
        if (sparse) {
            const Dev* w[]{&b.wq, &b.wk, &b.wv, &b.idx_q_proj, &b.idx_k_proj};
            float* y[]{e->qg_, e->kraw_, e->v_, e->idx_qraw_, e->idx_kraw_};
            projected = e->lin_mixed(w, y, 5, n);
        } else {
            const Dev* w4[]{&b.wq, &b.wk, &b.wv, &b.idx_k_proj};
            float* y4[]{e->qg_, e->kraw_, e->v_, e->idx_kraw_};
            projected = e->lin_mixed(w4, y4, 4, n);
        }
        if (!projected) {
            if (sparse) e->lin_pair(b.idx_q_proj, b.idx_k_proj, e->xn_, e->idx_qraw_, e->idx_kraw_, n, e->xq_);
            else e->lin(b.idx_k_proj, e->xn_, e->idx_kraw_, n, e->xq_);
        }
    }
    if (!projected) {
        const Dev* w[]{&b.wq, &b.wk, &b.wv};
        float* y[]{e->qg_, e->kraw_, e->v_};
        projected = e->lin_mixed(w, y, 3, n);
        if (!projected) {
            e->lin(b.wq, e->xn_, e->qg_, n, e->xq_);
            const Dev* wkv[]{&b.wk, &b.wv};
            float* ykv[]{e->kraw_, e->v_};
            if (!e->lin_mixed(wkv, ykv, 2, n)) e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, n, e->xq_);
            projected = true;
        }
    }
#if defined(__MUSA_BUILD__)
    if (qsa_5in1_single_on && saw() && !axes && allow_sparse_fused && n >= 1 && n <= 8 &&
        e->head_dim_ == 256 && q4_prep5in1_heads_ok(e->n_head_, e->n_kv_) &&
        (b.idx_block <= 0 || (e->idx_dim_ == 128 && b.idx_block <= 31))) {
        bool hachi_may_run = false;
        if (blk40_ring == 0 && providers[1] && bh::images(*e, e->bound()).empty()) {
            const auto& hcfg = bh::q4_hachi_cfg();
            if (hcfg.enabled && pos + n - 1 >= hcfg.min_seal_keys) {
                if (!e->recording_ || e->direct_) {
                    hachi_may_run = true;
                } else if (auto it = bh::states().find(e); it != bh::states().end()) {
                    const auto info = visit(e, Model::qwen4, e->bound(), il, 0, il);
                    if (auto sit = it->second.slots.find(bh::slot_key(info));
                        sit != it->second.slots.end() && sit->second.qwen_bank.sealed) {
                        hachi_may_run = true;
                    }
                }
            }
        }
        if (!hachi_may_run) {
            const Cache c = q4cache(e, b, e->bound());
            if (q4_fp16_kv_active(e)) {
                const bool fuse_idx_q = (b.idx_block > 0 && sparse && !axes && e->idx_dim_ == 128 && e->idx_heads_ > 0);
                int64_t st_base = pos;
                if (!axes && q4_sibling_tree_armed_match(e, n, &st_base)) {
                    herd::qsa_fp16::q4_prep_fp16_sibling_tree_musa(
                        e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
                        reinterpret_cast<uint16_t*>(c.k), reinterpret_cast<uint16_t*>(c.v),
                        b.idx_block > 0 ? e->idx_kraw_ : nullptr,
                        b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr,
                        b.idx_block > 0 ? b.idx_raw_ring : nullptr,
                        b.idx_block > 0 ? b.idx_pool : nullptr,
                        b.idx_block, e->n_rot_, e->theta_scale_, st_base >= 0 ? st_base : pos, first,
                        n, e->rms_eps_, at, e->st_, e->n_head_, e->n_kv_,
                        fuse_idx_q ? e->idx_qraw_ : nullptr,
                        fuse_idx_q ? fp(b.idx_q_norm) : nullptr,
                        fuse_idx_q ? e->idx_q_ : nullptr,
                        fuse_idx_q ? e->idx_heads_ : 0);
                } else if (n == 1) {
                    herd::qsa_fp16::q4_prep_fp16_musa(
                        e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
                        reinterpret_cast<uint16_t*>(c.k), reinterpret_cast<uint16_t*>(c.v),
                        b.idx_block > 0 ? e->idx_kraw_ : nullptr,
                        b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr,
                        b.idx_block > 0 ? b.idx_raw_ring : nullptr,
                        b.idx_block > 0 ? b.idx_pool : nullptr,
                        b.idx_block, e->n_rot_, e->theta_scale_, pos, first, e->rms_eps_, at, e->st_,
                        e->n_head_, e->n_kv_,
                        fuse_idx_q ? e->idx_qraw_ : nullptr,
                        fuse_idx_q ? fp(b.idx_q_norm) : nullptr,
                        fuse_idx_q ? e->idx_q_ : nullptr,
                        fuse_idx_q ? e->idx_heads_ : 0);
                } else {
                    herd::qsa_fp16::q4_prep_fp16_window_musa(
                        e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
                        reinterpret_cast<uint16_t*>(c.k), reinterpret_cast<uint16_t*>(c.v),
                        b.idx_block > 0 ? e->idx_kraw_ : nullptr,
                        b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr,
                        b.idx_block > 0 ? b.idx_raw_ring : nullptr,
                        b.idx_block > 0 ? b.idx_pool : nullptr,
                        b.idx_block, e->n_rot_, e->theta_scale_, pos, first, n, e->rms_eps_, at, e->st_,
                        e->n_head_, e->n_kv_,
                        fuse_idx_q ? e->idx_qraw_ : nullptr,
                        fuse_idx_q ? fp(b.idx_q_norm) : nullptr,
                        fuse_idx_q ? e->idx_q_ : nullptr,
                        fuse_idx_q ? e->idx_heads_ : 0, false);
                }
                if (sparse && !fuse_idx_q) {
                    if (at && q4_sibling_tree_armed_match(e, n, &st_base)) {
                        head_norm_rope_rows(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,
                                            e->idx_heads_, e->n_rot_, e->theta_scale_, n, e->rms_eps_,
                                            e->st_, e->sections_, at + 1);
                    } else {
                        head_norm_rope(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,
                                       e->idx_heads_, e->n_rot_, e->theta_scale_, first, n, e->rms_eps_,
                                       e->st_, nullptr, axes, e->sections_, at ? at + 1 : nullptr);
                    }
                }
                bool ph128_done = false;
                q4apply(e, b, c, e->bound(), il, 0, pos, n, at, room, b.idx_pool, sparse, false, false,
                        nullptr, nullptr, &ph128_done);
                if (ph128_done) e->lin(b.wo, e->att_, e->ao_, n);
                else q4project_out(e, b, n);
                return;
            }
            uint16_t *hot_k = nullptr, *hot_v = nullptr;
            q4_hot_tail_ptrs(e, il, e->bound(), hot_k, hot_v);
            if (hot_k && hot_v && !hot_tail_prepared) {
                if (!e->recording_) {
                    q4_hot_tail_prepare_single_seq(e, e->bound(), pos);
                } else {
                    q4_hot_tail_set_state(e, e->bound(), kHotTailHotAhead);
                }
            }
            if (n == 1) {
                herd::saw4::q4_prep_5in1_musa(
                    e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
                    c.k, c.ks, c.v, c.vs,
                    has_idx ? e->idx_kraw_ : nullptr,
                    has_idx ? fp(b.idx_k_norm) : nullptr,
                    has_idx ? b.idx_raw_ring : nullptr,
                    has_idx ? b.idx_pool : nullptr,
                    has_idx ? b.idx_block : 0, e->n_rot_, e->theta_scale_, pos, first, e->rms_eps_, at, e->st_,
                    blk40_ring > 0 ? nullptr : hot_k, blk40_ring > 0 ? nullptr : hot_v, e->n_head_, e->n_kv_,
                    idx_fmt, ring_mask);
            } else {
                herd::saw4::q4_prep_5in1_window_musa(
                    e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
                    c.k, c.ks, c.v, c.vs,
                    has_idx ? e->idx_kraw_ : nullptr,
                    has_idx ? fp(b.idx_k_norm) : nullptr,
                    has_idx ? b.idx_raw_ring : nullptr,
                    has_idx ? b.idx_pool : nullptr,
                    has_idx ? b.idx_block : 0, e->n_rot_, e->theta_scale_, pos, first, n, e->rms_eps_, at, e->st_,
                    blk40_ring > 0 ? nullptr : hot_k, blk40_ring > 0 ? nullptr : hot_v, e->n_head_, e->n_kv_,
                    idx_fmt, ring_mask);
            }
            if (sparse) {
                head_norm_rope(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,
                               e->idx_heads_, e->n_rot_, e->theta_scale_, first, n, e->rms_eps_,
                               e->st_, nullptr, axes, e->sections_, at ? at + 1 : nullptr);
            }
            bool ph128_done = false;
            q4apply(e, b, c, e->bound(), il, 0, pos, n, at, room, b.idx_pool, sparse, false, true,
                    hot_k, hot_v, &ph128_done);
            if (ph128_done) e->lin(b.wo, e->att_, e->ao_, n);
            else q4project_out(e, b, n);
            return;
        }
    }
#endif
#if defined(__MUSA_BUILD__)
    int64_t st_fb_base = pos;
    const bool sibling_tree_fb = !axes && at && q4_fp16_kv_active(e) && q4_sibling_tree_armed_match(e, n, &st_fb_base);
#endif
    if (has_idx) {
        if (idx_fmt != 0) {
            const int64_t idx_pos = pos;
            herd::saw4::q4_idx_store_pool_quant(
                e->idx_kraw_, fp(b.idx_k_norm), b.idx_raw_ring, b.idx_pool,
                e->idx_dim_, b.idx_block, e->n_rot_, e->theta_scale_, e->sections_,
                idx_pos, first, n, e->rms_eps_, idx_fmt, e->st_, at, axes ? e->blk_axes_ : nullptr);
        } else {
#if defined(__MUSA_BUILD__)
            if (sibling_tree_fb)
                e->idx_store_pool(b, st_fb_base >= 0 ? st_fb_base : pos, 1);
            else
#endif
                e->idx_store_pool(b, pos, n);
        }
        if (sparse) {
#if defined(__MUSA_BUILD__)
            if (sibling_tree_fb)
                head_norm_rope_rows(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_, e->idx_heads_,
                                    e->n_rot_, e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, at + 1);
            else
#endif
            head_norm_rope(e->idx_qraw_, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_, e->idx_heads_,
                           e->n_rot_, e->theta_scale_, first, n, e->rms_eps_, e->st_, nullptr, axes,
                           e->sections_, at ? at + 1 : nullptr);
        }
    }
#if defined(__MUSA_BUILD__)
    if (sibling_tree_fb)
        head_norm_rope_rows(e->qg_, 2 * e->head_dim_, fp(b.q_norm), e->q_, e->head_dim_, e->n_head_, e->n_rot_,
                            e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, at + 1);
    else
#endif
    head_norm_rope(e->qg_, 2 * e->head_dim_, fp(b.q_norm), e->q_, e->head_dim_, e->n_head_, e->n_rot_,
                   e->theta_scale_, first, n, e->rms_eps_, e->st_, nullptr, axes, e->sections_, at ? at + 1 : nullptr);
    q4store(e, b, pos, n, projected);
    bool ph128_done = false;
    q4apply(e, b, q4cache(e, b, e->bound()), e->bound(), il, 0, pos, n, at, room, b.idx_pool, sparse, false,
            false, nullptr, nullptr, &ph128_done);
    if (ph128_done) e->lin(b.wo, e->att_, e->ao_, n);
    else q4project_out(e, b, n);
}

int (*original_q4_head_key)(const Qwen4*, int, int) = nullptr;
int q4_head_key(const Qwen4* ce, int il, int n) {
    const int orig = original_q4_head_key(ce, il, n);
    auto* e = const_cast<Qwen4*>(ce);
    const auto& b = e->blocks_[size_t(il)];
    if (!providers[1] || !q4compressed(e) || b.gdn) return orig;
    auto& table = bh::states();
    if (e->opt_.batch != 0 && e->in_step_) {
        auto it = table.find(e);
        return orig + 32 * int(it != table.end() ? it->second.graph_epoch : 0);
    }
    if (e->recording_ && !e->direct_) fail("Qwen4 head_key called during graph capture");
    const int64_t pos = e->pos();
    bool sealed = false;
    if (auto it = table.find(e); it != table.end()) {
        const auto info = visit(e, Model::qwen4, e->bound(), il, 0, il);
        if (auto sit = it->second.slots.find(bh::slot_key(info)); sit != it->second.slots.end()) {
            auto& bank = sit->second.qwen_bank;
            if (bank.sealed && pos < bank.seal_end) {
                bank.reset();
                ++it->second.graph_epoch;
                if (e->opt_.graphs) {
                    e->drop_recordings();
                    e->trim_step_graphs(0, true);
                }
            }
            sealed = bank.sealed;
        }
    }
    const bool has_images = !bh::images(*e, e->bound()).empty();
    const bool blk40_ring_on = q4_blk40_ring_rows(e, il) > 0;
    const bool sparse = !blk40_ring_on && b.idx_block > 0 && pos + n > e->qsa_dense_limit(b.idx_block);
    const bool pending = !blk40_ring_on && !sealed && !sparse && !has_images &&
        n < kStageRows && e->kv_ring() == 0 && (e->n_kv_ == 1 || e->n_kv_ == 2) && pos + n >= bh::q4_hachi_cfg().min_seal_keys;
    if (orig < 0 || orig > (INT_MAX - 2) / 3) fail("Qwen4 head_key graph key overflow");
    if (pending && e->opt_.graphs) e->rec_off_ = std::max(e->rec_off_, 1);
    return orig * 3 + (sealed ? 1 : pending ? 2 : 0);
}

// Each card's archive is tagged and plane-major, as are the other CUDA
// owners. Preserve native QSA's one index record at each completed-block row;
// the incomplete raw tail is still saved/restored by Qwen4::save_layer/load_extra.
constexpr uint32_t q4_archive_version = 0x51340100u;
uint32_t q4_archive_tag(const Qwen4* e) noexcept {
    const uint32_t base = q4_fp16_kv_active(e) ? (q4_archive_version | 0x80u) : (q4_archive_version | uint32_t(layout));
    return base | (uint32_t(q4_idx_pool_fmt(e)) << 16);
}
size_t (*original_q4row_bytes)(const Qwen4*);
void (*original_q4save)(Qwen4*, int64_t, int64_t, uint8_t*);
void (*original_q4load)(Qwen4*, const uint8_t*, int64_t, int64_t, int64_t, int64_t);
template<class Fn> void engine_visits(Engine* e, int seq, Fn&& fn);

template<class Fn> void q4planes(const Qwen4* e, Fn&& fn) {
    const auto p = q4_planes(e);
    const size_t idx_pool_bytes = q4_idx_pool_block_bytes(e);
    for (int il = 0; il < int(e->blocks_.size()); ++il) {
        const auto& b = e->blocks_[il];
        if (!e->runs(il) || b.gdn) continue;
        const int ring = q4_blk40_ring_rows(e, il);
        fn(b.k_codes, p.key_codes, 1, ring);
        if (p.key_scales) fn(b.k_scales, p.key_scales, 1, ring);
        fn(b.v_codes, p.value_codes, 1, ring);
        if (p.value_scales) fn(b.v_scales, p.value_scales, 1, ring);
        if (b.idx_block > 0 && b.idx_pool != nullptr && ring == 0)
            fn(b.idx_pool, idx_pool_bytes, b.idx_block, 0);
    }
}
size_t q4row_bytes(const Qwen4* e) {
    if (!q4compressed(e)) return original_q4row_bytes(e);
    size_t size = sizeof(uint32_t);
    q4planes(e, [&](const void*, size_t bytes, int, int) { size += bytes; });
    return size;
}
void q4save(Qwen4* e, int64_t first, int64_t n, uint8_t* dst) {
    if (!q4compressed(e)) return original_q4save(e, first, n, dst);
    herd::turbo_kv::Rows range;
    if (!herd::turbo_kv::row_slice(e->opt_.max_context, first, n, first, n, sizeof(uint32_t), range))
        fail("Qwen4 save rows outside context");
    if (!n) return;
    const int src_seq = herd::turbo_kv::b1_vmm::save_source_seq(e, first, n);
    const auto state=bh::states().find(e);
    const uint32_t tag = q4_archive_tag(e);
    for (int64_t i = 0; i < n; ++i) std::memcpy(dst + i * sizeof(tag), &tag, sizeof(tag));
    dst += range.copy_bytes;
#if defined(__MUSA_BUILD__)
    if (src_seq == e->bound_ && q4_hot_tail_has(e) && q4_hot_tail_get_state(e, e->bound()) != kHotTailColdAhead) {
        const int64_t end = first + n;
        const int64_t tail_start = std::max(first, end & ~int64_t(herd::saw4::kHotTailBlock - 1));
        if (tail_start < end) {
            for (int il = 0; il < int(e->blocks_.size()); ++il) {
                const auto& b = e->blocks_[size_t(il)];
                if (!e->runs(il) || b.gdn) continue;
                uint16_t *hk = nullptr, *hv = nullptr;
                if (!q4_hot_tail_ptrs(e, il, e->bound(), hk, hv)) continue;
                const Cache c = q4cache(e, b, e->bound());
                if (c.k && c.ks && c.v && c.vs) {
                    herd::saw4::saw4_flush_hot_range_musa(
                        hk, hv, c.k, c.ks, c.v, c.vs, e->n_kv_,
                        tail_start, int(end - tail_start), e->st_);
                }
            }
        }
    }
#endif
    ck(cudaStreamSynchronize(cs(e->st_)), "Qwen4 compressed save rows");
    q4planes(e, [&](const void* ptr, size_t width, int per, int ring) {
        const void* live_ptr = (src_seq == e->bound_) ? ptr : e->seq_buf(src_seq, const_cast<void*>(ptr));
        const auto* src = static_cast<const uint8_t*>(live_ptr);
        if (per == 1 && ring > 0) {
            const int64_t keep = std::min<int64_t>(n, int64_t(ring));
            const int64_t drop = n - keep;
            if (drop > 0) std::memset(dst, 0, size_t(drop) * width);
            const int64_t tail_first = first + drop;
            const int64_t phys0 = tail_first % int64_t(ring);
            const int64_t part1 = std::min<int64_t>(keep, int64_t(ring) - phys0);
            if (part1 > 0)
                ck(cudaMemcpy(dst + size_t(drop) * width, src + size_t(phys0) * width, size_t(part1) * width, cudaMemcpyDeviceToHost), "Qwen4 save ring KV part1");
            const int64_t part2 = keep - part1;
            if (part2 > 0)
                ck(cudaMemcpy(dst + size_t(drop + part1) * width, src, size_t(part2) * width, cudaMemcpyDeviceToHost), "Qwen4 save ring KV part2");
        } else if (per == 1) {
            const bh::ColdPlane* cold=nullptr;
            if (state!=bh::states().end())
                if (auto i=state->second.planes.find(live_ptr);i!=state->second.planes.end()) cold=&i->second;
            if (cold) cold->download(first,n,dst);
            else ck(cudaMemcpy(dst,src+first*width,n*width,cudaMemcpyDeviceToHost),"Qwen4 save KV plane");
        } else {
            const int64_t lo = first / per, hi = (first + n) / per;
            std::memset(dst, 0, n * width);
            if (hi > lo)
                ck(cudaMemcpy2D(dst + (lo * per + per - 1 - first) * width, per * width,
                    src + lo * width, width, width, hi - lo, cudaMemcpyDeviceToHost), "Qwen4 save QSA pool");
        }
        dst += n * width;
    });
}
void q4load(Qwen4* e, const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (!q4compressed(e)) return original_q4load(e, src, from, count, first, n);
    herd::turbo_kv::Rows range;
    if (!herd::turbo_kv::row_slice(e->opt_.max_context, from, count, first, n, sizeof(uint32_t), range))
        fail("Qwen4 load rows outside saved context");
    if (!n) return;
    const uint32_t expect_tag = q4_archive_tag(e);
    for (int64_t i = 0; i < n; ++i) {
        uint32_t tag;
        std::memcpy(&tag, src + range.archive_offset + i * sizeof(tag), sizeof(tag));
        if (tag != expect_tag) fail("Qwen4 archive layout/version mismatch");
    }
    if (auto i = bh::states().find(e); i != bh::states().end()) i->second.restore(e->st_);
    if (extensions_active()) engine_visits(e, e->bound(), [&](const VisitV2& info) {
        ArchiveIdentity id{};
        id.schema = expect_tag;
        id.prefix_tokens = from + count;
        const ArchiveV2 a{info, id, {uint64_t(first), uint64_t(n)}, const_cast<uint8_t*>(src),
                          size_t(count) * q4row_bytes(e)};
        dispatch<&ExtensionV2::on_load>(a);
    });
    src += range.archive_plane_bytes;
    e->cover(first + n);
    ck(cudaStreamSynchronize(cs(e->st_)), "Qwen4 compressed load rows");
    q4planes(e, [&](void* ptr, size_t width, int per, int ring) {
        auto* dst = static_cast<uint8_t*>(ptr);
        if (per == 1 && ring > 0) {
            const int64_t keep = std::min<int64_t>(n, int64_t(ring));
            const int64_t drop = n - keep;
            const int64_t tail_first = first + drop;
            const int64_t phys0 = tail_first % int64_t(ring);
            const int64_t part1 = std::min<int64_t>(keep, int64_t(ring) - phys0);
            if (part1 > 0)
                ck(cudaMemcpyAsync(dst + size_t(phys0) * width, src + size_t(tail_first - from) * width,
                                   size_t(part1) * width, cudaMemcpyHostToDevice, cs(e->st_)), "Qwen4 load ring KV part1");
            const int64_t part2 = keep - part1;
            if (part2 > 0)
                ck(cudaMemcpyAsync(dst, src + size_t(tail_first + part1 - from) * width,
                                   size_t(part2) * width, cudaMemcpyHostToDevice, cs(e->st_)), "Qwen4 load ring KV part2");
        } else if (per == 1) {
            ck(cudaMemcpyAsync(dst + first * width, src + (first - from) * width, n * width,
                               cudaMemcpyHostToDevice, cs(e->st_)), "Qwen4 load KV plane");
        } else {
            const int64_t lo = (first + per) / per - 1, hi = (first + n) / per;
            if (hi > lo)
                ck(cudaMemcpy2DAsync(dst + lo * width, width, src + (lo * per + per - 1 - from) * width,
                    per * width, width, hi - lo, cudaMemcpyHostToDevice, cs(e->st_)), "Qwen4 load QSA pool");
        }
        src += count * width;
    });
    ck(cudaStreamSynchronize(cs(e->st_)), "Qwen4 compressed load completion");
#if defined(__MUSA_BUILD__)
    if (q4_hot_tail_has(e)) {
        const int64_t end = first + n;
        const int64_t r_start = std::max(first, end - int64_t(herd::saw4::kHotTailSlots));
        const int r_rows = int(end - r_start);
        if (r_rows > 0) {
            bool launched = false;
            for (int il = 0; il < int(e->blocks_.size()); ++il) {
                const auto& b = e->blocks_[size_t(il)];
                if (!e->runs(il) || b.gdn) continue;
                uint16_t *hk = nullptr, *hv = nullptr;
                if (!q4_hot_tail_ptrs(e, il, e->bound(), hk, hv)) continue;
                const Cache c = q4cache(e, b, e->bound());
                if (c.k && c.ks && c.v && c.vs) {
                    herd::saw4::saw4_restore_hot_from_saw_musa(
                        c.k, c.ks, c.v, c.vs, hk, hv, e->n_kv_, r_start, r_rows, e->st_);
                    launched = true;
                }
            }
            if (launched) ck(cudaStreamSynchronize(cs(e->st_)), "Qwen4 hot-tail restore");
        }
        q4_hot_tail_set_state(e, e->bound(), kHotTailSync);
    }
#endif
    if (auto sit = bh::states().find(e); sit != bh::states().end()) {
        bool had_sealed = false;
        for (int il = 0; il < int(e->blocks_.size()); ++il) {
            const auto& b = e->blocks_[size_t(il)];
            if (!e->runs(il) || b.gdn) continue;
            const auto info = visit(e, Model::qwen4, e->bound(), il, 0, il);
            auto it = sit->second.slots.find(bh::slot_key(info));
            if (it == sit->second.slots.end()) continue;
            if (it->second.qwen_bank.sealed) had_sealed = true;
            it->second.qwen_keys = q4cache(e, b, e->bound()).k;
            it->second.qwen_index.reset();
            it->second.qwen_bank.reset();
            it->second.obs_count = 0;
            it->second.obs_start = it->second.obs_end = -1;
        }
        if (had_sealed && e->opt_.batch != 0 && providers[1]) {
            sit->second.q4_sealed_recordings_stale = true;
            ++sit->second.graph_epoch;
        }
    }
    if (providers[1] && e->opt_.graphs) {
        e->drop_recordings();
        e->trim_step_graphs(0, true);
    }
}

void (*original_lfgeometry)(Lfm2Moe*);
void lfgeometry(Lfm2Moe* e) {
    if (layout==KvLayout::turbo4v || layout==KvLayout::q4kv) fail("turbo4v/q4kv is Inkling2-only");
    original_lfgeometry(e);
    if (e->head_dim_ != 256)
        fail("LFM2 MoE (lfm2moe) compressed attention requires 256-wide heads; set HERD_TQ_KV=none");
    if (!e->q8() || e->n_head_ / e->n_kv_ > 8)
        fail("LFM2 MoE (lfm2moe) requires --kv q8_0 and at most eight query heads per KV head");
}

void lfalloc(Lfm2Moe* e) {
    const auto p = planes(e->n_kv_ * e->head_dim_);
    float* state = e->state_;
    for (int il = 0; il < int(e->blocks_.size()); ++il) {
        if (!e->runs(il)) continue;
        auto& b = e->blocks_[il];
        if (b.attn) {
            b.k_codes = static_cast<int8_t*>(e->kv_alloc(p.key_codes, 1));
            b.k_scales = p.key_scales ? static_cast<uint16_t*>(e->kv_alloc(p.key_scales, 1)) : nullptr;
            b.v_codes = static_cast<int8_t*>(e->kv_alloc(p.value_codes, 1));
            b.v_scales = p.value_scales ? static_cast<uint16_t*>(e->kv_alloc(p.value_scales, 1)) : nullptr;
        } else {
            b.past = state;
            state += size_t(2) * e->n_embd_;
        }
    }
    e->chunk_ = int(std::clamp<size_t>((size_t(16) << 20) / (size_t(e->n_head_) * e->opt_.max_context), 1, e->rows_));
}

enum class LfmPath { prefill, decode, rows_decode };
void lftrace(LfmPath path, int rows) {
    static const bool trace = herd::seam_trace_enabled();
    if (!trace) return;
    static thread_local unsigned hits[3][2]{};
    constexpr const char* names[]{"prefill", "decode", "rows-decode"};
    const auto kind = static_cast<unsigned>(path);
    if (hits[kind][rows > 1]++ < 4)
        std::fprintf(stderr, "[herd] LFM2 MoE %s compressed write+%s rows=%d\n", layout_name, names[kind], rows);
}

void lfdecode(Lfm2Moe* e, Cache c, float* q, float* out, int64_t pos, int n, const long long* at, int room, float scale) {
    // The score arena includes at least one (max, sum, V) record per head.
    const int stride = std::max(e->head_dim_ + 2, e->opt_.max_context);
    decode(q, c, pos, n, false, at, room, out, e->head_dim_, e->n_head_, e->n_kv_, scale, e->st_, e->score_, stride);
}

void lmrows(Lfm2Moe* e, Lfm2Moe::Block& b, int n) {
    const int width = e->n_kv_ * e->head_dim_, hq = e->n_head_ * e->head_dim_;
    const float scale = 1.f / std::sqrt(float(e->head_dim_));
    e->lin(b.wq, e->xn_, e->qraw_, n, e->xq_);
    e->lin(b.wk, e->xn_, e->kraw_, n, e->xq_);
    e->lin(b.wv, e->xn_, e->v_, n, e->xq_);
    head_norm_rope_rows(e->qraw_, e->head_dim_, fp(b.q_norm), e->q_, e->head_dim_, e->n_head_, e->n_rot_,
                        e->theta_scale_, n, e->rms_eps_, e->st_, 1, e->at_ + 1);
    head_norm_rope_rows(e->kraw_, e->head_dim_, fp(b.k_norm), e->k_, e->head_dim_, e->n_kv_, e->n_rot_,
                        e->theta_scale_, n, e->rms_eps_, e->st_, 1, e->at_ + 1);
    for (int i = 0; i < n; ++i) {
        const auto& r = e->rows_of_[i];
        auto buf = [&](auto* p) { return p ? static_cast<decltype(p)>(e->seq_buf(r.seq, p)) : nullptr; };
        Cache c{buf(b.k_codes), buf(b.k_scales), buf(b.v_codes), buf(b.v_scales)};
        const auto* at = e->at_ + 2 * i;
        store(c, e->k_ + size_t(i) * width, e->v_ + size_t(i) * width, width, r.pos, 1, at, e->st_);
        const auto old = std::exchange(e->pos_, r.pos);
        const int room = e->room(1);
        e->pos_ = old;
        lfdecode(e, c, e->q_ + size_t(i) * hq, e->att_ + size_t(i) * hq, r.pos, 1, at, room, scale);
    }
    lftrace(LfmPath::rows_decode, n);
    e->lin(b.wo, e->att_, e->ao_, n);
}

void lfattn(Lfm2Moe* e, Lfm2Moe::Block& b, int64_t pos, int n) {
    if (e->rows_of_) return lmrows(e, b, n);
    const long long* at = e->recording_ ? e->at_ : nullptr;
    const float scale = 1.f / std::sqrt(float(e->head_dim_));
    e->lin(b.wq, e->xn_, e->qraw_, n, e->xq_);
    head_norm_rope(e->qraw_, e->head_dim_, fp(b.q_norm), e->q_, e->head_dim_, e->n_head_, e->n_rot_,
                   e->theta_scale_, pos, n, e->rms_eps_, e->st_, nullptr, nullptr, 1, at ? at + 1 : nullptr);
    e->lin(b.wk, e->xn_, e->kraw_, n, e->xq_);
    head_norm_rope(e->kraw_, e->head_dim_, fp(b.k_norm), e->k_, e->head_dim_, e->n_kv_, e->n_rot_,
                   e->theta_scale_, pos, n, e->rms_eps_, e->st_, nullptr, nullptr, 1, at ? at + 1 : nullptr);
    e->lin(b.wv, e->xn_, e->v_, n, e->xq_);
    Cache c{b.k_codes, b.k_scales, b.v_codes, b.v_scales};
    store(c, e->k_, e->v_, e->n_kv_ * e->head_dim_, pos, n, at, e->st_);
    const bool prefill = !at && n >= kStageRows && e->score_n_ >=
        herd::turbo3::prefill_reserve_floats(e->n_head_, e->head_dim_) + size_t(4) * e->n_head_;
    if (prefill) {
        herd::turbo3::attend_prefill_turbo3(e->q_, c.k, c.ks, reinterpret_cast<const uint8_t*>(c.v), e->att_,
            e->head_dim_, e->n_head_, e->n_kv_, pos, n, false, scale, 0, 0, false, e->blas_, e->score_, e->score_n_,
            nullptr, 0, e->st_, turbo4(), c.vs, saw() ? KvCodec::kSaw4K4V : KvCodec::kTurbo3V,
            nullptr, 0, nullptr, bh::prefill_half_gemm);
    } else {
        lfdecode(e, c, e->q_, e->att_, pos, n, at, at ? e->room(n) : 0, scale);
    }
    lftrace(prefill ? LfmPath::prefill : LfmPath::decode, n);
    e->lin(b.wo, e->att_, e->ao_, n);
}

// Inkling holds one pointer per K/V plane. Each allocation is still owned and
// rebound by Engine, with row-interleaved Q8/SAW scales where required.
void ialloc(Inkling2* e) {
    if ((layout==KvLayout::turbo4v || layout==KvLayout::q4kv) && extensions_active())
        fail("Inkling2 turbo4v/q4kv does not support BFLA or Hachi");
    if (layout==KvLayout::q4kv && (e->n_kv_%2))
        fail("Inkling2 q4kv requires an even KV head count");
    if (layout==KvLayout::q4kv && e->opt_.kv_format != KvFmt::kQ8_0)
        fail("Inkling2 q4kv requires --kv q8_0");
    // Native geometry runs first, preserving its format, draft, split and
    // multi-sequence gates. Only full visits take the compressed owner.
    if (e->head_dim_ != 128 || e->n_kv_ <= 0 || e->n_head_ <= 0 || e->n_head_%e->n_kv_ ||
        e->n_head_/e->n_kv_ > 4 || e->n_rel_ <= 0 || e->n_rel_ > 128 || e->opt_.kv_resident)
        fail("Inkling2 compressed KV requires resident 128-wide heads and at most four query heads per KV head");
    if (e->int8_dot_)
        fail("Inkling2 compressed KV is incompatible with STRATA_KV_INT8; use HERD_TQ_KV=none for native Q8_0 scores");
    e->ring_ = std::min(e->opt_.max_context, e->window_ + e->rows_);
    e->keep_ = std::min(e->ring_, e->window_);
    const auto p = planes(e->n_kv_*128);
    float* state = e->state_;
    for (size_t i = 0; i < e->slots_.size(); ++i) {
        auto& s = e->slots_[i];
        if (!e->runs(s.il)) continue;
        s.past = state;
        state += e->past_floats();
        if (e->blocks_[s.il].swa) {
            const size_t bytes = size_t(e->ring_) * e->kv_row();
            s.keys = static_cast<uint16_t*>(e->seq_alloc(bytes,"the attention cache"));
            s.vals = static_cast<uint16_t*>(e->seq_alloc(bytes,"the attention cache"));
        } else {
            auto info = visit(e, Model::inkling2, e->bound(), s.il, i < size_t(e->n_layer_) ? 0 : 1 + (i-e->n_layer_)/(e->core_end_-e->core_start_), i);
            dispatch<&ExtensionV2::preflight>(info);
            const auto alloc=[&](size_t width) -> uint16_t* {
                if (!providers[1] || !e->opt_.kv_grow || e->opt_.vram_pool || e->opt_.batch!=0 ||
                    e->split_ || e->again_!=SIZE_MAX || !e->vmm_)
                    return static_cast<uint16_t*>(e->kv_alloc(width,1));
                bh::ColdPlane owner;
                if (!owner.plane.reserve(e->opt_.max_context,width,e->device_,e->st_)) fail("reserve Inkling2 KV plane");
                auto* base=static_cast<uint16_t*>(owner.plane.data());
                bh::states()[e].planes.emplace(base,std::move(owner));
                e->bufs_.push_back({base,width,1});
                return base;
            };
            s.keys=alloc(p.key_bytes());
            s.vals=alloc(p.value_bytes());
            dispatch<&ExtensionV2::on_alloc>(info,e->opt_.max_context);
        }
    }
}

using IHead = void (*)(Inkling2*, Layer&, int, int);
IHead original_ihead;
struct InkCall { Inkling2* engine; int layer; };
thread_local InkCall ink;
void ihead(Inkling2* e, Layer& l, int il, int n) {
    struct Restore { InkCall previous; ~Restore() { ink = previous; } } restore{ink};
    ink = {e, il};
    original_ihead(e,l,il,n);
}
bool full_ink() { return ink.engine && !ink.engine->blocks_[ink.layer].swa; }
using IQkv = decltype(&ink_qkv);
using IQkvWin = decltype(&ink_qkv_win);
using IQkvRows = decltype(&ink_qkv_rows);
using IClips = decltype(&ink_clips);
using IAttn = decltype(&ink_attend);
using IAttnRows = decltype(&ink_attend_rows);
using IAttnBatch = decltype(&ink_attend_batch);
IQkv original_iqkv;
IQkvWin original_iqkv_win;
IQkvRows original_iqkv_rows;
IClips original_iclips;
IAttn original_iattn;
IAttnRows original_iattn_rows;
IAttnBatch original_iattn_batch;

// The full layer never consumes its upstream cache bytes. Reuse its now
// idle score scratch for the fused kernels' FP16 ring stores; the same
// kernels leave the completed K/V in their ordinary FP32 output arrays.
std::pair<uint16_t*,uint16_t*> ink_stage(int n) {
    auto* e = ink.engine;
    const size_t cells = size_t(n) * e->n_kv_ * 128;
    if (cells > e->score_n_) fail("Inkling2 staging exceeds its score scratch");
    auto* p = reinterpret_cast<uint16_t*>(e->score_);
    return {p,p+cells};
}
void istore(const uint16_t* keys, const uint16_t* vals, const float* k, const float* v,
            int64_t pos, int n, const long long* at, void* st) {
    auto* ek = const_cast<uint16_t*>(keys);
    auto* ev = const_cast<uint16_t*>(vals);
    const int width = ink.engine->n_kv_*128;
    if (saw()) {
        const auto p = planes(width);
        auto* scratch = reinterpret_cast<uint8_t*>(ink.engine->score_);
        if (p.row_bytes()*size_t(n) > ink.engine->score_n_*sizeof(float)) fail("Inkling2 SAW staging exceeds scratch");
        auto* ks = reinterpret_cast<uint16_t*>(scratch + p.key_codes*n);
        auto* vc = reinterpret_cast<uint8_t*>(ks) + p.key_scales*n;
        auto* vs = reinterpret_cast<uint16_t*>(vc+p.value_codes*n);
        herd::saw4::store_inkling(k,scratch,ks,width,0,n,nullptr,st);
        herd::saw4::store_value(v,vc,vs,width,0,n,nullptr,st);
        herd::ink_kv::scatter_saw(scratch,ks,vc,vs,ek,ev,width,pos,n,at,st);
    } else {
        if (turbo4()) herd::turbo4::store_key_inkling(k,ek,width,pos,n,at,st);
        else herd::turbo3::store_key(k,ek,width,pos,n,at,0,st);
        if (layout==KvLayout::q4kv) herd::ink_kv::store_q4k(v,ev,width,pos,n,at,st);
        else if (layout==KvLayout::turbo4v) herd::turbo4::store_key(v,ev,width,pos,n,at,st);
        else herd::turbo3::store_inkling(v,ev,width,pos,n,at,st);
    }
}
void iqkv(const InkQkv& a, void* st) {
    if (!full_ink()) return original_iqkv(a,st);
    auto b = a;
    std::tie(b.keys,b.vals) = ink_stage(1);
    b.ring = 1; b.kvq8 = b.kvq4 = b.kv8 = false;
    original_iqkv(b,st);
    istore(a.keys,a.vals,a.k,a.v,a.pos,1,a.at,st);
}
void iqkv_win(const InkQkv& a,int n,float* ks,float* vs,size_t stride,unsigned bits,void* st) {
    if (!full_ink()) return original_iqkv_win(a,n,ks,vs,stride,bits,st);
    auto b = a;
    std::tie(b.keys,b.vals) = ink_stage(n);
    b.ring = n; b.kvq8 = b.kvq4 = b.kv8 = false;
    original_iqkv_win(b,n,ks,vs,stride,bits,st);
    istore(a.keys,a.vals,a.k,a.v,a.pos,n,a.at,st);
}
void iqkv_rows(const InkQkv& a,const InkQkvRows& r,int n,void* st) {
    if (!full_ink()) return original_iqkv_rows(a,r,n,st);
    auto b = a;
    auto dst = r;
    auto [k,v] = ink_stage(n);
    const int width = a.n_kv*a.dim;
    b.ring = 1; b.kvq8 = b.kvq4 = b.kv8 = false;
    for (int i=0;i<n;++i) {
        dst.keys[i] = k + size_t(i)*width;
        dst.vals[i] = v + size_t(i)*width;
    }
    original_iqkv_rows(b,dst,n,st);
    for (int i=0;i<n;++i) istore(r.keys[i],r.vals[i],a.k+size_t(i)*width,a.v+size_t(i)*width,0,1,a.at+2*i,st);
}
void iclips(const InkClips& a,void* st) {
    if (!full_ink()) return original_iclips(a,st);
    auto b = a;
    b.cache[1] = b.cache[2] = nullptr;
    original_iclips(b,st);
    istore(a.cache[1],a.cache[2],a.x[1],a.x[2],a.pos,a.rows,a.at,st);
}
void iattend(const InkAttn& a,void* st,int seq,bool prefill) {
    auto* e = ink.engine;
    const int pass = e->pass_of(ink.layer);
    const auto info = visit(e,Model::inkling2,seq,ink.layer,pass,e->slot_of(ink.layer,pass));
    const Range rows{uint64_t(a.pos),uint64_t(a.rows)};
    auto committed=info;
    // This visit has already enqueued the authoritative KV write on the
    // same stream. A speculative window must never publish its proposed rows.
    if (!a.at && !e->windowed_ && !e->win_) committed.commit_epoch.committed=rows.first+rows.count;
    if (!provider_attention({committed,rows,{0,uint64_t(a.pos+a.rows)},a.q,a.r,a.rel_bias,a.sink,a.gate,a.keys,a.vals,a.out,
                              uint32_t(a.n_head),uint32_t(a.n_kv),uint32_t(a.dim),uint32_t(a.n_rel),uint32_t(a.extent),e->log_alpha_},prefill,a.at,
                              {reinterpret_cast<int8_t*>(const_cast<uint16_t*>(a.keys)),nullptr,
                               reinterpret_cast<int8_t*>(const_cast<uint16_t*>(a.vals)),nullptr})) {
        herd::ink_kv::Attention b{a.q,a.r,a.rel_bias,a.sink,a.gate,nullptr,nullptr,a.out,a.pos,
                                   a.rows,a.n_head,a.n_kv,a.dim,a.n_rel,a.extent,e->opt_.max_context,0,0};
        if (!herd::ink_kv::attend_compressed(b,a.keys,a.vals,int(layout),a.at,e->score_,e->score_n_,st)) fail("Inkling2 compressed attention launch failed");
    }
    if (a.q8) strata::kernels::native_quantize_q8_1(a.out,a.q8,a.n_head*a.dim*a.rows,1,st);
    if (!a.at && !e->windowed_ && !e->win_) dispatch<&ExtensionV2::on_commit>(info,rows);
    static thread_local unsigned hits[2]{};
    if (herd::seam_trace_enabled() && hits[prefill]++ < 4)
        std::fprintf(stderr,"[herd] Inkling2 %s compressed write+%s visit=%u layer=%u rows=%d\n",
                     layout_name,prefill ? "prefill" : "decode",info.visit_slot,info.physical_layer,a.rows);
}
void iattn(const InkAttn& a,void* st) {
    if (!full_ink()) return original_iattn(a,st);
    iattend(a,st,ink.engine->rows_of_ ? ink.engine->rows_of_[0].seq : ink.engine->bound(),a.rows>1);
}
bool iattn_batch(const InkAttn& a,void* st) {
    if (!full_ink()) return original_iattn_batch(a,st);
    iattend(a,st,ink.engine->bound(),true);
    return true;
}
void iattn_rows(const InkAttn& a,const InkAttnRows& r,void* st) {
    if (!full_ink()) return original_iattn_rows(a,r,st);
    const size_t hq = size_t(a.n_head)*a.dim;
    for (int i=0;i<a.rows;++i) {
        const auto row = ink.engine->rows_of_[i];
        auto b = a;
        b.rows=1; b.pos=row.pos; b.at+=2*i;
        b.q+=i*hq; b.gate+=i*hq; b.out+=i*hq;
        b.r+=size_t(i)*a.n_head*a.n_rel; b.sink+=size_t(i)*a.n_head;
        b.keys=r.keys[i]; b.vals=r.vals[i];
        iattend(b,st,row.seq,false);
    }
}

template<class E, class Fn>
void each_plane(E* e, Fn fn) {
    const auto p = planes(e->n_kv_*e->head_dim_);
    if constexpr (std::is_same_v<std::remove_const_t<E>,Inkling2>) {
        for (size_t i=0;i<e->slots_.size();++i) {
            auto& s=e->slots_[i];
            if (!e->blocks_[s.il].swa && e->runs(s.il)) {
                fn(s.keys,p.key_bytes()); fn(s.vals,p.value_bytes());
            }
        }
    } else {
        for (int i=0;i<int(e->blocks_.size());++i) {
            auto& b=e->blocks_[i];
            if (!e->runs(i)) continue;
            if constexpr (std::is_same_v<std::remove_const_t<E>, Lfm2Moe>) {
                if (!b.attn) continue;
            } else if (b.gdn) continue;
            fn(b.k_codes,p.key_codes); fn(b.k_scales,p.key_scales);
            fn(b.v_codes,p.value_codes); fn(b.v_scales,p.value_scales);
        }
    }
}
template<class E> size_t row_bytes(const E* e) {
    // The marker is part of every logical row. Never accept native or a
    // different owner layout based on a coincidental aggregate width.
    size_t size=sizeof(uint32_t);
    each_plane(e,[&](auto*,size_t bytes){ size+=bytes; });
    return size;
}
template<class E> constexpr uint32_t model_marker() {
    if constexpr (std::is_same_v<E, Inkling2>) return 0x494b0200u;
    if constexpr (std::is_same_v<E, Lfm2Moe>) return 0x4c460200u;
    return 0x51570200u;
}
void retire_ink(Engine* e,bh::State& state);
template<class E> void save_rows(E* e,int64_t first,int64_t n,uint8_t* dst) {
    herd::turbo_kv::Rows slice;
    if (!herd::turbo_kv::row_slice(e->opt_.max_context,first,n,first,n,4,slice)) fail("save rows outside context");
    if (!n) return;
    const uint32_t tag=model_marker<E>()|uint32_t(layout);
    for (int64_t i=0;i<n;++i) std::memcpy(dst+i*4,&tag,4);
    const bh::State* state=nullptr;
    if constexpr (std::is_same_v<E,Inkling2> || std::is_same_v<E,Qwen35>)
        if (auto i=bh::states().find(e);i!=bh::states().end()) state=&i->second;
    ck(cudaStreamSynchronize(cs(e->st_)),"compressed save rows");
    auto* archive = dst;
    dst+=n*4;
    each_plane(e,[&](auto* ptr,size_t width){
        if (!width) return;
        const bh::ColdPlane* cold=nullptr;
        if (state)
            if (auto i=state->planes.find(ptr);i!=state->planes.end()) cold=&i->second;
        if (cold) cold->download(first,n,dst);
        else ck(cudaMemcpy(dst,reinterpret_cast<const uint8_t*>(ptr)+size_t(first)*width,size_t(n)*width,
                           cudaMemcpyDeviceToHost),"compressed save rows");
        dst+=size_t(n)*width;
    });
    if (extensions_active()) engine_visits(e,e->bound(),[&](const VisitV2& info) {
        ArchiveV2 a{info,{}, {uint64_t(first),uint64_t(n)}, archive, size_t(n)*row_bytes(e)};
        a.identity.schema = tag;
        a.identity.prefix_tokens = first+n;
        dispatch<&ExtensionV2::on_save>(a);
    });
}
template<class E> void load_rows(E* e,const uint8_t* src,int64_t from,int64_t count,int64_t first,int64_t n) {
    herd::turbo_kv::Rows slice;
    if (!herd::turbo_kv::row_slice(e->opt_.max_context,from,count,first,n,4,slice)) fail("load rows outside context");
    if (!n) return;
    for (int64_t i=0;i<n;++i) {
        uint32_t tag;
        std::memcpy(&tag,src+size_t(first-from+i)*4,4);
        if (tag!=(model_marker<E>()|uint32_t(layout))) fail("archive layout/version mismatch");
    }
    if constexpr (std::is_same_v<E,Inkling2>) {
        if (auto i=bh::states().find(e); i!=bh::states().end()) {
            if (i->second.graph_live) retire_ink(e,i->second);
            i->second.bank_frontier=0;
            i->second.restore(e->st_);
        }
    } else if constexpr (std::is_same_v<E,Qwen35>) {
        if (auto i=bh::states().find(e); i!=bh::states().end()) i->second.restore(e->st_);
    }
    if (extensions_active()) engine_visits(e,e->bound(),[&](const VisitV2& info) {
        ArchiveIdentity id{};
        id.schema = model_marker<E>()|uint32_t(layout);
        id.prefix_tokens = from+count;
        const ArchiveV2 a{info,id,
                          {uint64_t(first),uint64_t(n)},const_cast<uint8_t*>(src),size_t(count)*row_bytes(e)};
        dispatch<&ExtensionV2::on_load>(a);
    });
    src+=size_t(count)*4;
    e->cover(first+n);
    ck(cudaStreamSynchronize(cs(e->st_)),"compressed load rows");
    each_plane(e,[&](auto* ptr,size_t width){
        if (!width) return;
        ck(cudaMemcpy(reinterpret_cast<uint8_t*>(ptr)+size_t(first)*width,src+size_t(first-from)*width,size_t(n)*width,cudaMemcpyHostToDevice),"compressed load rows");
        src+=size_t(count)*width;
    });
}

template<class Fn> void engine_visits(Engine* e, int seq, Fn&& fn) {
    if (auto* inkling=dynamic_cast<Inkling2*>(e)) {
        for (size_t i=0;i<inkling->slots_.size();++i) {
            const int il=inkling->slots_[i].il;
            if (!inkling->runs(il) || inkling->blocks_[il].swa) continue;
            const int pass=i<size_t(inkling->n_layer_) ? 0 :
                1+(i-inkling->n_layer_)/(inkling->core_end_-inkling->core_start_);
            fn(visit(e,Model::inkling2,seq,il,pass,i));
        }
    } else if (auto* q=dynamic_cast<Qwen35*>(e)) {
        for (int il=0;il<int(q->blocks_.size());++il)
            if (q->runs(il) && !q->blocks_[il].gdn) fn(visit(e,Model::qwen35,seq,il,0,il));
    } else if (auto* q=dynamic_cast<Qwen4*>(e)) {
        for (int il=0;il<int(q->blocks_.size());++il)
            if (q->runs(il) && !q->blocks_[il].gdn)
                fn(visit(e,Model::qwen4,seq,il,0,il));
    }
}
void retire_ink(Engine* e,bh::State& state) {
    // drop_recordings preserves graphs stamped with the current call.
    ++e->rec_call_;
    e->drop_recordings();
    e->trim_step_graphs(0,true);
    ck(cudaStreamSynchronize(cs(e->st_)),"Inkling2 graph retirement");
    for (auto& [_,slot]:state.slots) if (slot.graph_lease) {
        if (slot.bank->retire_graph(state.graph_epoch)!=bh::bi::Result::ok) fail("Inkling2 graph retirement");
        slot.graph_lease=false;
    }
    ++state.graph_epoch;
    state.graph_live=false;
}
using Run=void (*)(Engine*,const int32_t*,int);
Run original_run;
void run(Engine* e,const int32_t* tokens,int n) {
#if defined(__MUSA_BUILD__)
    if (q4_hot_tail_has(e) && !e->recording_ && !e->rows_of_ && n >= 1 && n <= 4) {
        q4_hot_tail_prepare_single_seq(e, e->bound(), e->pos_);
    }
#endif
    if ((q4_vmm && dynamic_cast<Qwen4*>(e)) || (q35_vmm && dynamic_cast<Qwen35*>(e))) {
        auto& state=bh::states().at(e);
        state.running=n==1 && !e->win_ && !e->windowed_ && e->images_.empty() &&
            std::none_of(state.planes.begin(),state.planes.end(),[&](const auto& entry) {
                const auto& p=entry.second;
                return size_t(e->pos_) < p.sealed_at;
            });
        struct End { bh::State& s; ~End() { s.running=false; } } done{state};
        return original_run(e,tokens,n);
    }
    if (!providers[1] || !dynamic_cast<Inkling2*>(e)) return original_run(e,tokens,n);
    auto& state=bh::states()[e];
    const bool changed=state.image_generation!=e->images_set_;
    const auto end=uint64_t(e->pos_)+n;
    const bool map_tail=std::any_of(state.planes.begin(),state.planes.end(),[&](const auto& entry) {
        return !entry.second.plane.is_range_mapped(e->pos_,end);
    });
    const bool boundary=n!=1 || changed || map_tail || e->windowed_ || e->win_ || e->image_at(e->pos_) || !state.bank_frontier ||
                        uint64_t(e->pos_)<state.bank_frontier || uint64_t(e->pos_)+1-state.bank_frontier>=bh::seal_interval;
    if (end<bh::minimum_seal && !map_tail && !changed && !state.graph_live) {
        return original_run(e,tokens,n);
    }
    if (boundary && state.graph_live) retire_ink(e,state);
    else if (!state.bank_frontier && e->opt_.graphs) {
        ++e->rec_call_;
        e->drop_recordings();
        e->trim_step_graphs(0,true);
        ck(cudaStreamSynchronize(cs(e->st_)),"Inkling2 first seal retirement");
    }
    if (boundary) state.restore(e->st_);
    struct Running { bh::State& s; ~Running() { s.running=false; s.resealing=false; } } running{state};
    state.running=true;
    state.resealing=boundary;
    // Graph banks borrow both planes: keeping them mapped through graph
    // retirement avoids duplicating near-exact K/V banks at peak context.
    state.borrow_values=!state.planes.empty();
    state.borrow_keys=e->opt_.graphs && !state.planes.empty();
    if (boundary) {
        const bool graphs=e->opt_.graphs;
        struct Restore { Engine* e; bool graphs; ~Restore() { e->opt_.graphs=graphs; } } restore{e,graphs};
        e->opt_.graphs=false;
        original_run(e,tokens,n);
        state.image_generation=e->images_set_;
        state.bank_frontier=end>=bh::minimum_seal && n==1 && !e->windowed_ && !e->win_ ? end : 0;
        if (state.bank_frontier && graphs && !state.borrow_keys && !state.planes.empty()) {
            size_t available=0;
            for (const auto& [_,p]:state.planes) available+=p.plane.punchable_bytes(0,state.bank_frontier);
            if (available) {
                ck(cudaStreamSynchronize(cs(e->st_)),"Inkling2 cold KV retirement");
                size_t freed=0;
                auto* inkling=static_cast<Inkling2*>(e);
                engine_visits(e,e->bound(),[&](const VisitV2& info) {
                    const auto i=state.slots.find(bh::slot_key(info));
                    if (i==state.slots.end() || i->second.sealed!=state.bank_frontier) return;
                    const auto& slot=inkling->slots_[info.visit_slot];
                    auto& keys=state.planes.at(slot.keys);
                    auto& values=state.planes.at(slot.vals);
                    const auto end=state.bank_frontier;
                    if (keys.plane.punchable_bytes(0,end)+values.plane.punchable_bytes(0,end)
                        <=i->second.bank->mapped_bytes()) return;
                    freed+=keys.punch(end,e->st_)+values.punch(end,e->st_);
                });
                if (freed) herd::vmm::settle_mappings(e->device_);
                if (freed && herd::seam_trace_enabled())
                    std::fprintf(stderr,"[herd] Inkling2 VMM cold KV released %zu bytes\n",freed);
            }
        }
        return;
    }
    if (e->opt_.graphs && !state.graph_live) {
        engine_visits(e,e->bound(),[&](const VisitV2& info) {
            auto i=state.slots.find(bh::slot_key(info));
            if (i==state.slots.end() || !i->second.banked) return;
            if (i->second.bank->acquire_graph(state.graph_epoch)!=bh::bi::Result::ok) fail("Inkling2 graph lease");
            i->second.graph_lease=true;
        });
        state.graph_live=true;
    }
    original_run(e,tokens,n);
}
using TrimKv = size_t (*)(Engine*, int64_t);
TrimKv original_trim_kv = nullptr;
size_t trim_kv_cuda(Engine* e, int64_t end) {
    const size_t freed = original_trim_kv(e, end);
    if (providers[0]) {
        for (Engine* card = e; card; card = card->next_.get()) {
            bh::states()[card].prompts[unsigned(card->bound())].admit(card->pos_, end, card->opt_.max_context);
        }
    }
    return freed;
}

using Cover=void (*)(Engine*,int64_t);
Cover original_cover;
void cover(Engine* e,int64_t end) {
    herd::turbo_kv::b1_vmm::reclaim_on_cover(e, [](Engine* cur) {
#if defined(__MUSA_BUILD__)
        if (auto* q4 = dynamic_cast<Qwen4*>(cur); q4 && q4_hot_tail_has(q4)) {
            if (q4->pos_ > 0 && q4->kv_rows_ >= q4->pos_) {
                q4_hot_tail_set_state(q4, 0, kHotTailColdAhead);
                q4_hot_tail_sync_all_layers(q4, 0, q4->pos_);
            } else {
                q4_hot_tail_set_state(q4, 0, kHotTailSync);
            }
        }
#else
        (void)cur;
#endif
    });
    original_cover(e,end);
    auto i=bh::states().find(e);
    if (i==bh::states().end() || i->second.planes.empty()) return;
    auto& state=i->second;
    if ((q4_vmm && dynamic_cast<Qwen4*>(e)) || (q35_vmm && dynamic_cast<Qwen35*>(e))) {
        const auto target=std::max(end,e->kv_rows_for(end));
        std::vector<herd::vmm::VmmKvPlane::Range> missing;
        std::vector<bh::ColdPlane*> restore;
        size_t bytes=0;
        for (auto& [_,p]:state.planes) {
            const size_t parked=p.backing.size()/p.plane.row_bytes();
            const bool exact=parked && (!state.running || end>p.dense_limit);
            if (exact) restore.push_back(&p);
            const size_t first=exact ? 0 : parked;
            const size_t needed=exact ? std::max<size_t>(end,parked) : size_t(end);
            if (needed<=first || p.plane.is_range_mapped(first,needed)) continue;
            const auto to=std::min<size_t>(std::max<size_t>(target,needed),p.plane.max_rows());
            bytes+=p.plane.missing_bytes(first,to);
            missing.push_back({&p.plane,first,to});
        }
        if (!missing.empty() && (!e->ensure_vram_for_kv(bytes,true) ||
            !herd::vmm::VmmKvPlane::ensure_ranges(missing.data(),missing.size(),e->st_)))
            throw KvFull(dynamic_cast<Qwen4*>(e) ? "not enough VRAM to map required Qwen4 KV; existing rows are preserved"
                                                 : "not enough VRAM to map required Qwen35 KV; existing rows are preserved");
        for (auto* p:restore) p->upload(e->st_);
        return;
    }
    // Inkling calls outside the retained decode graph need exact rows.
    if (!state.running) {
        if (state.graph_live && std::any_of(state.planes.begin(),state.planes.end(),[](const auto& entry) {
            return !entry.second.backing.empty();
        })) retire_ink(e,state);
        state.restore(e->st_);
    }
    std::vector<herd::vmm::VmmKvPlane::Range> missing;
    size_t bytes=0, mapped=0, reserved=0;
    for (auto& [_,p]:state.planes) {
        mapped+=p.plane.mapped_bytes();
        reserved+=p.plane.reserved_bytes();
        const size_t first=p.backing.size()/p.plane.row_bytes();
        const auto target=std::min<int64_t>(p.plane.max_rows(),std::max(end,e->kv_rows_for(end)));
        if (size_t(end)>first && !p.plane.is_range_mapped(first,end)) {
            bytes+=p.plane.missing_bytes(first,target);
            missing.push_back({&p.plane,first,size_t(target)});
        }
    }
    if (!missing.empty()) {
        size_t free=0,total=0;
        ck(cudaMemGetInfo(&free,&total),"Inkling2 KV budget");
        if (herd::seam_trace_enabled())
            std::fprintf(stderr,"[herd] Inkling2 KV ledger end=%lld planes=%zu mapped=%zu reserved=%zu missing=%zu free=%zu total=%zu\n",
                         (long long)end,state.planes.size(),mapped,reserved,bytes,free,total);
        if (!e->ensure_vram_for_kv(bytes,true) ||
            !herd::vmm::VmmKvPlane::ensure_ranges(missing.data(),missing.size(),e->st_))
            throw KvFull("not enough VRAM to map required Inkling2 KV; existing rows are preserved");
    }
}
using Keep=void (*)(Engine*,int);
using Reset=void (*)(Engine*);
Reset original_destroy;
void destroy(Engine* e) {
    herd::turbo_kv::b1_vmm::release_engine(e);
    auto& table=bh::states();
    if (auto i=table.find(e);i!=table.end()) {
        int device;
        ck(cudaGetDevice(&device),"CUDA attention engine device");
        if (device!=e->device_) ck(cudaSetDevice(e->device_),"CUDA attention engine device");
        ++e->rec_call_;
        e->drop_recordings();
        e->trim_step_graphs(0,true);
        ck(cudaStreamSynchronize(cs(e->st_)),"CUDA attention engine retirement");
        if (i->second.graph_live) {
            for (auto& [_,slot]:i->second.slots) if (slot.graph_lease &&
                slot.bank->retire_graph(i->second.graph_epoch)!=bh::bi::Result::ok) fail("Inkling2 graph destruction");
        }
        table.erase(i);
        if (device!=e->device_) ck(cudaSetDevice(device),"CUDA attention restore device");
    }
#if defined(__MUSA_BUILD__)
    // Destroy all captured MUSA GraphExecs & P2P mailboxes BEFORE freeing hot_tail / QSA buffers / Engine::dev_allocs_!
    if (herd_musa_pre_engine_destroy) herd_musa_pre_engine_destroy(e);
    q4_hot_tail_free(e);
    if (herd_musa_free_qsa_done_cnt) herd_musa_free_qsa_done_cnt(e->device_);
#endif
    original_destroy(e);
}
Keep original_keep;
Reset original_reset;
void keep(Engine* e,int n) {
    const auto first=e->pos_;
    const auto offered=e->win_;
    if (n<offered && dynamic_cast<Inkling2*>(e)) {
        if (auto i=bh::states().find(e); i!=bh::states().end()) {
            if (i->second.graph_live) retire_ink(e,i->second);
            i->second.bank_frontier=0;
        }
    }
    original_keep(e,n);
    // Native keep restores convolution state. Full KV has no ring aliasing:
    // rejected rows become invisible by position and are overwritten before
    // becoming visible again, including when a graph replays its store nodes.
    if (!extensions_active()) return;
    if (n<offered) {
        if (auto i = bh::states().find(e); i != bh::states().end())
            i->second.prompts.erase(unsigned(e->bound()));
        ck(cudaStreamSynchronize(cs(e->st_)),"compressed KV rollback");
    }
    engine_visits(e,e->bound(),[&](const VisitV2& info) {
        if (n<offered) dispatch<&ExtensionV2::on_rollback>(info,Range{uint64_t(first+n),uint64_t(offered-n)});
        dispatch<&ExtensionV2::on_commit>(info,Range{uint64_t(first),uint64_t(n)});
    });
}
void reset(Engine* e) {
    // Wave M10-R4 (P0): Upstream Engine::reset() ends with tail-recursive `if (next_) next_->reset();`,
    // which GCC/Clang compiles into a TCO self-jump bypassing the Dobby hook on GPU1 (`e1`).
    // Walk `e->next_` at the top frame before `if (!extensions_active())` and guard depth with RAII.
    thread_local int reset_depth = 0;
    const bool is_top = (reset_depth == 0);
    (void)is_top;
    if (is_top) {
        herd::turbo_kv::b1_vmm::release_on_reset(e, [](Engine* cur) {
#if defined(__MUSA_BUILD__)
            if (auto* q4 = dynamic_cast<Qwen4*>(cur); q4 && q4_hot_tail_has(q4) && cur->bound_ == 1) {
                const int64_t p0 = cur->seqs_[0].pos;
                if (p0 > 0 && cur->seqs_[0].kv_rows >= p0) {
                    q4_hot_tail_set_state(q4, 0, kHotTailColdAhead);
                    q4_hot_tail_sync_all_layers(q4, 0, p0);
                } else {
                    q4_hot_tail_set_state(q4, 0, kHotTailSync);
                }
            }
#else
            (void)cur;
#endif
        });
    }
#if defined(__MUSA_BUILD__)
    if (is_top) {
        for (Engine* cur = e; cur != nullptr; cur = cur->next_.get()) {
            if (q4_hot_tail_has(cur)) q4_hot_tail_set_state(cur, cur->bound(), kHotTailSync);
        }
    }
#endif
    struct ResetDepthGuard {
        int& depth;
        ~ResetDepthGuard() { --depth; }
    } depth_guard{reset_depth};
    ++reset_depth;
    if (!extensions_active()) return original_reset(e);
    const auto retired=e->rec_call_++;
    int previous_device;
    ck(cudaGetDevice(&previous_device),"compressed KV graph retirement device");
    struct RestoreDevice { int device; ~RestoreDevice() { (void)cudaSetDevice(device); } } restore{previous_device};
    if (previous_device != e->device_) ck(cudaSetDevice(e->device_),"compressed KV graph retirement device");
    if (dynamic_cast<Inkling2*>(e)) {
        if (auto i=bh::states().find(e);i!=bh::states().end()) {
            if (i->second.graph_live) retire_ink(e,i->second);
            i->second.restore(e->st_);
            i->second.bank_frontier=0;
        }
    }
    if ((q4_vmm && dynamic_cast<Qwen4*>(e)) || (q35_vmm && dynamic_cast<Qwen35*>(e))) {
        if (auto i=bh::states().find(e);i!=bh::states().end()) {
            for (auto& [_,p]:i->second.planes) {
                std::vector<uint8_t>().swap(p.backing);
                p.sealed_at=0;
            }
        }
    }
#if defined(__MUSA_BUILD__)
    bool need_drop = (dynamic_cast<Inkling2*>(e) != nullptr) ||
                     (q4_vmm && dynamic_cast<Qwen4*>(e) != nullptr) ||
                     (q35_vmm && dynamic_cast<Qwen35*>(e) != nullptr) ||
                     (e->graphs_.size() > 32);
    if (!need_drop) {
        if (auto i = bh::states().find(e); i != bh::states().end()) {
            if (i->second.graph_live || i->second.q4_sealed_recordings_stale) {
                need_drop = true;
            } else {
                for (const auto& [_, slot] : i->second.slots) {
                    if (slot.qwen_bank.sealed || slot.banked) {
                        need_drop = true;
                        break;
                    }
                }
            }
        }
    }
    if (need_drop) {
        e->drop_recordings();
        e->trim_step_graphs(0, true);
    }
#else
    e->drop_recordings();
    e->trim_step_graphs(0,true);
#endif
    if (auto i=bh::states().find(e); i!=bh::states().end())
        i->second.prompts.clear();
    ck(cudaStreamSynchronize(cs(e->st_)),"compressed KV graph retirement");
    engine_visits(e,e->bound(),[&](const VisitV2& info){
        dispatch<&ExtensionV2::on_graph_epoch_retire>(info,retired);
    });
    original_reset(e);
    engine_visits(e,e->bound(),[&](const VisitV2& info){
        dispatch<&ExtensionV2::on_graph_epoch>(info);
        dispatch<&ExtensionV2::on_reset>(info);
    });
}

void (*original_load_state)(Engine*, const uint8_t*, int64_t);
void load_state(Engine* e, const uint8_t* src, int64_t pos) {
    // Wave M10-R4 (P0): Upstream Engine::load_state() ends with tail-recursive
    // `if (next_) next_->load_state(src + card_state_bytes(), pos);`, which TCO compiles into a
    // self-jump bypassing the Dobby hook on GPU1 (`e1`)! Snapshot every card's pre-load {pos_, state}
    // BEFORE original_load_state() overwrites cur->pos_ = pos, then restore every card symmetrically.
    thread_local int load_state_depth = 0;
    const bool is_top = (load_state_depth == 0);
    (void)is_top;
    if (is_top) {
        herd::turbo_kv::b1_vmm::reclaim_on_load_state(e, pos, [pos](Engine* cur) {
#if defined(__MUSA_BUILD__)
            if (auto* q4 = dynamic_cast<Qwen4*>(cur); q4 && q4_hot_tail_has(q4)) {
                q4_hot_tail_set_state(q4, 0, (pos > 0 && q4->kv_rows_ >= pos) ? kHotTailColdAhead : kHotTailSync);
            }
#else
            (void)cur;
#endif
        });
    }
#if defined(__MUSA_BUILD__)
    struct LoadStateCardSnap {
        Qwen4* q4 = nullptr;
        int64_t old_pos = 0;
        uint8_t old_state = kHotTailSync;
    };
    std::vector<LoadStateCardSnap> card_snaps;
    if (is_top) {
        for (Engine* cur = e; cur != nullptr; cur = cur->next_.get()) {
            if (auto* q4 = dynamic_cast<Qwen4*>(cur); q4 && q4_hot_tail_has(q4)) {
                card_snaps.push_back(LoadStateCardSnap{
                    q4, q4->pos_, q4_hot_tail_get_state(q4, q4->bound()),
                });
            }
        }
    }
#endif
    const int64_t old_pos = e->pos_;
    if (pos < old_pos && extensions_active()) {
        const bool vmm_or_ink = dynamic_cast<Inkling2*>(e) || (q35_vmm && dynamic_cast<Qwen35*>(e)) ||
                                (q4_vmm && dynamic_cast<Qwen4*>(e));
        int previous_device;
        ck(cudaGetDevice(&previous_device), "compressed KV load_state device");
        struct RestoreDevice { int device; ~RestoreDevice() { (void)cudaSetDevice(device); } } restore{previous_device};
        if (previous_device != e->device_) ck(cudaSetDevice(e->device_), "compressed KV load_state device");
        if (vmm_or_ink) {
            if (auto i = bh::states().find(e); i != bh::states().end()) {
                if (i->second.graph_live) retire_ink(e, i->second);
                i->second.restore(e->st_);
                i->second.bank_frontier = 0;
            }
        }
        if (auto i = bh::states().find(e); i != bh::states().end())
            i->second.prompts.erase(unsigned(e->bound()));
        ck(cudaStreamSynchronize(cs(e->st_)), "compressed KV load_state rollback");
        engine_visits(e, e->bound(), [&](const VisitV2& info) {
            if (vmm_or_ink || pos == 0) dispatch<&ExtensionV2::on_reset>(info);
            else dispatch<&ExtensionV2::on_rollback>(info, Range{uint64_t(pos), uint64_t(old_pos - pos)});
        });
    }
    {
        struct LoadStateDepthGuard {
            int& depth;
            ~LoadStateDepthGuard() { --depth; }
        } depth_guard{load_state_depth};
        ++load_state_depth;
        original_load_state(e, src, pos);
    }
#if defined(__MUSA_BUILD__)
    if (is_top && !card_snaps.empty()) {
        int prev_dev = 0;
        bool have_prev_dev = false;
        int cur_dev = -1;
        struct RestoreDev {
            bool& active;
            int& dev;
            ~RestoreDev() {
                if (active) (void)cudaSetDevice(dev);
            }
        } restore{have_prev_dev, prev_dev};
        for (const auto& snap : card_snaps) {
            Qwen4* q4 = snap.q4;
            const int seq = q4->bound();
            // Always restore on crossed_block (even when old_pos <= pos_block + 128):
            // prefill->eval(1024)->load_state(1023) leaves hot_tail[64..126] unwritten (zeros)!
            const bool crossed_block =
                pos < snap.old_pos && pos > 0 &&
                pos < (snap.old_pos & ~int64_t(herd::saw4::kHotTailBlock - 1));
            const bool was_cold_ahead = (snap.old_state == kHotTailColdAhead);
            if ((crossed_block || was_cold_ahead) && pos > 0 &&
                (pos & (herd::saw4::kHotTailBlock - 1)) != 0) {
                if (!have_prev_dev) {
                    ck(cudaGetDevice(&prev_dev), "Q4 hot-tail load_state device");
                    cur_dev = prev_dev;
                    have_prev_dev = true;
                }
                if (cur_dev != q4->device_) {
                    ck(cudaSetDevice(q4->device_), "Q4 hot-tail load_state set device");
                    cur_dev = q4->device_;
                }
                for (int il = 0; il < int(q4->blocks_.size()); ++il) {
                    const auto& b = q4->blocks_[size_t(il)];
                    if (!q4->runs(il) || b.gdn) continue;
                    q4_restore_hot_tail_layer(q4, b, il, seq, pos);
                }
            }
            q4_hot_tail_set_state(q4, seq, kHotTailSync);
        }
    }
#endif
}

void (*original_copy_seq)(Engine*, int, int);
void copy_seq(Engine* e, int from, int to) {
    // Wave M10-K (P0 Bugfix): Upstream Engine::copy_seq ends with tail-recursive
    // `if (next_) next_->copy_seq(from, to);`, which GCC/Clang compiles into a TCO
    // self-jump (`jmp +0x60`), completely bypassing the Dobby hook on GPU1 (`e1`)!
    // Without walking `e->next_` here, `e1->hot_tail[to]` stayed uncopied (all-zero or
    // stale cross-request garbage) and M8-D `prepare_batch` flushed zeros over GPU1's
    // cold SAW4 KV tail on `pos % 64 != 0` slots.
    // Guard with thread_local RAII depth so non-TCO builds never double-copy `e1`.
    thread_local int copy_seq_depth = 0;
    const bool is_top = (copy_seq_depth == 0);
    bool moved = false;
    if (is_top && e && from != to && from >= 0 && to >= 0 &&
        from < e->sequences() && to < e->sequences()) {
        moved = herd::turbo_kv::b1_vmm::try_copy_seq_move(
            e, from, to,
            [](Engine* cur, int from_seq, int64_t pos_val) {
#if defined(__MUSA_BUILD__)
                if (auto* q4 = dynamic_cast<Qwen4*>(cur); q4 && q4_hot_tail_has(q4) &&
                    q4_hot_tail_get_state(q4, from_seq) != kHotTailColdAhead && pos_val > 0) {
                    for (int il = 0; il < int(q4->blocks_.size()); ++il) {
                        const auto& b = q4->blocks_[size_t(il)];
                        if (!q4->runs(il) || b.gdn) continue;
                        q4_flush_hot_tail_layer(q4, b, il, from_seq, pos_val);
                    }
                }
#else
                (void)cur;
                (void)from_seq;
                (void)pos_val;
#endif
            },
            [](Engine*) {});
    }
    if (!moved) {
        struct CopySeqDepthGuard {
            int& depth;
            ~CopySeqDepthGuard() { --depth; }
        } depth_guard{copy_seq_depth};
        ++copy_seq_depth;
        original_copy_seq(e, from, to);
    }
    if (!is_top || from == to) return;

    for (Engine* cur = e; cur != nullptr; cur = cur->next_.get()) {
#if defined(__MUSA_BUILD__)
        q4_hot_tail_copy_seq(cur, from, to);
#endif
        if (!extensions_active()) continue;
        auto state = bh::states().find(cur);
        if (state == bh::states().end()) continue;
        // Native copy transfers authoritative rows and recurrent state, not the
        // destination's derived summaries or sealed bank. Its card guard is gone.
        int previous_device;
        ck(cudaGetDevice(&previous_device), "compressed KV copy device");
        struct RestoreDevice { int device; ~RestoreDevice() { (void)cudaSetDevice(device); } } restore{previous_device};
        if (previous_device != cur->device_) ck(cudaSetDevice(cur->device_), "compressed KV copy device");
        if (state->second.graph_live) retire_ink(cur, state->second);
        state->second.bank_frontier = 0;
        state->second.prompts.erase(unsigned(to));
        bool had_qwen_seal = false;
        if (auto* q4 = dynamic_cast<Qwen4*>(cur)) {
            for (int il = 0; il < int(q4->blocks_.size()); ++il) {
                const auto info = visit(cur, Model::qwen4, to, il, 0, il);
                if (auto sit = state->second.slots.find(bh::slot_key(info)); sit != state->second.slots.end()) {
                    if (sit->second.qwen_bank.sealed) had_qwen_seal = true;
                }
            }
        }
        engine_visits(cur, to, [](const VisitV2& info) { dispatch<&ExtensionV2::on_reset>(info); });
        if (had_qwen_seal) {
            ++state->second.graph_epoch;
            if (cur->opt_.batch != 0) state->second.q4_sealed_recordings_stale = true;
            if (cur->opt_.graphs) {
                cur->drop_recordings();
                cur->trim_step_graphs(0, true);
            }
        }
    }
}

} // namespace

#if defined(__MUSA_BUILD__)
// Admit only stores to the Qwen4 draft block. Main blocks can have a hot tail.
extern "C" __attribute__((visibility("default"))) bool herd_q4_saw4_draft_rows_ready(
    const void* engine_ptr, int n) noexcept {
    const auto* q4 = dynamic_cast<const strata::poly::Qwen4*>(
        static_cast<const strata::poly::Engine*>(engine_ptr));
    return original_q4store && q4 && q4compressed(q4) && q4_saw4_store_rows_ready(q4, n);
}

extern "C" __attribute__((visibility("default"))) void herd_q4_hot_tail_prepare_single(
    void* engine_ptr, int seq, int64_t pos) noexcept {
    if (!engine_ptr) return;
    try {
        q4_hot_tail_prepare_single_seq(static_cast<strata::poly::Engine*>(engine_ptr), seq, pos);
    } catch (...) {
    }
}

extern "C" __attribute__((visibility("default"))) void herd_q4_hot_tail_prepare_batch(
    void* engine_ptr, const int* seqs, int n) noexcept {
    if (!engine_ptr || !seqs || n <= 0) return;
    try {
        auto* e = static_cast<strata::poly::Engine*>(engine_ptr);
        for (int i = 0; i < n; ++i) {
            q4_hot_tail_prepare_batch_seq(e, seqs[i], -1);
        }
    } catch (...) {
    }
}

extern "C" __attribute__((visibility("default"))) void herd_q4_hot_tail_mark_hot_ahead(
    void* engine_ptr, int seq) noexcept {
    if (!engine_ptr || seq < 0) return;
    try {
        auto* root = static_cast<strata::poly::Engine*>(engine_ptr);
        for (Engine* cur = root; cur != nullptr; cur = cur->next_.get()) {
            if (auto* q4 = dynamic_cast<Qwen4*>(cur)) {
                q4_hot_tail_mark_hot_ahead_one(q4, seq, cur != root);
            }
        }
    } catch (...) {
    }
}

// Wave CDM-15C: Full-wave 146-CTA (dense) / 154-CTA (sparse) DRW2 blk.40 pair prep
// (lin_mixed(n=2) + q4_prep_5in1_window_musa(rows=2, hot=nullptr) + optional sparse row1 idx_q RoPE)
// + row-1 attention/wo companion. Strictly avoids 18-CTA CF-04 herd_imma_qsa_mixed_prep_rN!
extern "C" __attribute__((visibility("default"))) bool herd_q4_drw2_prep_pair(
    void* engine_ptr, int il, int64_t pos_keep) noexcept {
    if (!engine_ptr || !original_q4attn || !original_q4store) return false;
    try {
        auto* e = dynamic_cast<Qwen4*>(static_cast<Engine*>(engine_ptr));
        if (!e || !q4compressed(e) || !saw() || e->rows_of_) return false;
        if (il < 0 || il >= int(e->blocks_.size()) || il != e->n_layer_) return false;
        auto& b = e->blocks_[size_t(il)];
        if (b.gdn || e->head_dim_ != 256 || !q4_prep5in1_heads_ok(e->n_head_, e->n_kv_)) return false;
        if (e->buf_rows_ < 2 || !e->xn_ || !e->qg_ || !e->q_ || !e->kraw_ || !e->v_) return false;
        if (!b.wq.p || !b.wk.p || !b.wv.p || !b.q_norm.p || !b.k_norm.p) return false;

        int64_t first0 = 0;
        const auto* axes = e->turns(pos_keep, 2, &first0);
        if (axes) return false;

        // Draft block must never have a hot-tail arena; fail closed if one exists.
        uint16_t *hk = nullptr, *hv = nullptr;
        if (q4_hot_tail_ptrs(e, il, e->bound(), hk, hv)) return false;

        const auto* at = e->recording_ ? e->at_ : nullptr;
        const int room = at ? e->room(1) : 0;
        const int64_t pos_next = pos_keep + 1;
        const int blk40_ring = q4_blk40_ring_rows(e, il);
        const int64_t ring_mask = blk40_ring > 0 ? int64_t(blk40_ring - 1) : 0;
        const bool has_idx = q4_block_has_idx(e, b, il);
        const int idx_fmt = int(q4_idx_pool_fmt(e));
        const bool sparse = has_idx && (at ? room : pos_next + 1) > e->qsa_dense_limit(b.idx_block);

        constexpr bool qsa_5in1_single_on = true;
        constexpr bool qsa_sparse_fused_prep_on = true;
        if (!qsa_5in1_single_on) return false;
        if (sparse && !qsa_sparse_fused_prep_on) return false;

        if (has_idx) {
            if (e->idx_dim_ != 128 || b.idx_block > 31 || !b.idx_k_proj.p || !b.idx_k_norm.p ||
                !b.idx_raw_ring || !b.idx_pool || !e->idx_kraw_) {
                return false;
            }
            if (sparse && (!b.idx_q_proj.p || !b.idx_q_norm.p || !e->idx_qraw_ || !e->idx_q_)) {
                return false;
            }
        }

        // Preserve HachiWare / sealed-bank bypass parity with q4attn().
        if (blk40_ring == 0 && providers[1] && bh::images(*e, e->bound()).empty()) {
            const auto& hcfg = bh::q4_hachi_cfg();
            if (hcfg.enabled && pos_next >= hcfg.min_seal_keys) {
                if (!e->recording_ || e->direct_) return false;
                if (auto it = bh::states().find(e); it != bh::states().end()) {
                    const auto info = visit(e, Model::qwen4, e->bound(), il, 0, il);
                    if (auto sit = it->second.slots.find(bh::slot_key(info));
                        sit != it->second.slots.end() && sit->second.qwen_bank.sealed) {
                        return false;
                    }
                }
            }
        }

        const Cache c = q4cache(e, b, e->bound());
        const bool fp16_kv = q4_fp16_kv_active(e);
        if (fp16_kv) {
            if (!c.k || !c.v) return false;
        } else {
            if (!c.k || !c.ks || !c.v || !c.vs) return false;
        }

        // Full-wave lin_mixed(n=2): 4 matrices (146 CTA) in dense mode, 5 matrices (154 CTA) in sparse mode.
        bool projected = false;
        if (has_idx) {
            if (sparse) {
                const Dev* w5[]{&b.wq, &b.wk, &b.wv, &b.idx_q_proj, &b.idx_k_proj};
                float* y5[]{e->qg_, e->kraw_, e->v_, e->idx_qraw_, e->idx_kraw_};
                projected = e->lin_mixed(w5, y5, 5, 2);
            } else {
                const Dev* w4[]{&b.wq, &b.wk, &b.wv, &b.idx_k_proj};
                float* y4[]{e->qg_, e->kraw_, e->v_, e->idx_kraw_};
                projected = e->lin_mixed(w4, y4, 4, 2);
            }
        } else {
            const Dev* w3[]{&b.wq, &b.wk, &b.wv};
            float* y3[]{e->qg_, e->kraw_, e->v_};
            projected = e->lin_mixed(w3, y3, 3, 2);
        }
        if (!projected) return false;

        const bool fuse_idx_q = (fp16_kv && b.idx_block > 0 && sparse && e->idx_dim_ == 128 && e->idx_heads_ > 0);
        if (fp16_kv) {
            herd::qsa_fp16::q4_prep_fp16_window_musa(
                e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
                reinterpret_cast<uint16_t*>(c.k), reinterpret_cast<uint16_t*>(c.v),
                b.idx_block > 0 ? e->idx_kraw_ : nullptr,
                b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr,
                b.idx_block > 0 ? b.idx_raw_ring : nullptr,
                b.idx_block > 0 ? b.idx_pool : nullptr,
                b.idx_block, e->n_rot_, e->theta_scale_, pos_keep, first0, 2, e->rms_eps_, at, e->st_,
                e->n_head_, e->n_kv_,
                fuse_idx_q ? e->idx_qraw_ : nullptr,
                fuse_idx_q ? fp(b.idx_q_norm) : nullptr,
                fuse_idx_q ? e->idx_q_ : nullptr,
                fuse_idx_q ? e->idx_heads_ : 0, fuse_idx_q);
        } else {
            herd::saw4::q4_prep_5in1_window_musa(
                e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
                c.k, c.ks, c.v, c.vs,
                has_idx ? e->idx_kraw_ : nullptr,
                has_idx ? fp(b.idx_k_norm) : nullptr,
                has_idx ? b.idx_raw_ring : nullptr,
                has_idx ? b.idx_pool : nullptr,
                has_idx ? b.idx_block : 0, e->n_rot_, e->theta_scale_, pos_keep, first0, 2, e->rms_eps_, at, e->st_,
                nullptr, nullptr, e->n_head_, e->n_kv_, idx_fmt, ring_mask);
        }

        if (sparse && !fuse_idx_q) {
            const size_t iq = size_t(e->idx_heads_) * size_t(e->idx_dim_);
            head_norm_rope(e->idx_qraw_ + iq, e->idx_dim_, fp(b.idx_q_norm), e->idx_q_, e->idx_dim_,
                           e->idx_heads_, e->n_rot_, e->theta_scale_, first0 + 1, 1, e->rms_eps_,
                           e->st_, nullptr, nullptr, e->sections_, at ? at + 3 : nullptr);
        }
        return true;
    } catch (...) {
        return false;
    }
}

extern "C" __attribute__((visibility("default"))) void herd_q4_drw2_attend_row1(
    void* engine_ptr, int il, int64_t pos_next) {
    auto* e = dynamic_cast<Qwen4*>(static_cast<Engine*>(engine_ptr));
    if (!e || il < 0 || il >= int(e->blocks_.size())) {
        fail("herd_q4_drw2_attend_row1: invalid engine or layer");
    }
    auto& b = e->blocks_[size_t(il)];
    const auto* at = e->recording_ ? e->at_ : nullptr;
    const int room = at ? e->room(1) : 0;
    const bool has_idx = q4_block_has_idx(e, b, il);
    const bool sparse = has_idx && (at ? room : pos_next + 1) > e->qsa_dense_limit(b.idx_block);
    const Cache c = q4cache(e, b, e->bound());
    const size_t hq = size_t(e->n_head_) * size_t(e->head_dim_);

    // Exception-safe RAII guard: shift ONLY q_ and qg_ to row 1; NEVER shift att_ (q4apply writes att_[0]
    // and q4project_out reads att_[0] + shifted qg_ gate to write ao_[0]!).
    struct Drw2QShiftGuard {
        Qwen4* q4;
        float* saved_q;
        float* saved_qg;
        ~Drw2QShiftGuard() {
            q4->q_ = saved_q;
            q4->qg_ = saved_qg;
        }
    } q_guard{e, e->q_, e->qg_};
    e->q_ = q_guard.saved_q + hq;
    e->qg_ = q_guard.saved_qg + 2u * hq;

    const bool fp16_kv = q4_fp16_kv_active(e);
    bool ph128_done = false;
    q4apply(e, b, c, e->bound(), il, 0, pos_next, 1, at, room, b.idx_pool, sparse, false,
            /*q_rotated=*/!fp16_kv, nullptr, nullptr, &ph128_done);
    if (ph128_done) e->lin(b.wo, e->att_, e->ao_, 1);
    else q4project_out(e, b, 1);
}

// RC-6: SAW4K4V + blk40_ring > 0 readiness & DRW2B prep/attend helpers (MUSA).
extern "C" __attribute__((visibility("default"))) bool herd_q4_drw2b_saw4_ring_ready(
    void* engine_ptr, int il) noexcept {
    if (!engine_ptr) return false;
    auto* e = dynamic_cast<Qwen4*>(static_cast<Engine*>(engine_ptr));
    return e && q4compressed(e) && saw() && q4_blk40_ring_rows(e, il) > 0;
}

bool herd_q4_drw2b_saw4_ring_prep_all_impl(
    void* engine_ptr, int il, int hit_n, int sub_m, bool* out_any_sparse) noexcept {
    if (out_any_sparse) *out_any_sparse = false;
    if (!engine_ptr || !out_any_sparse || !original_q4attn || !original_q4store) return false;
    if (hit_n < 1 || hit_n > 8 || sub_m < 2 || sub_m > 8) return false;
    const int tot_m = hit_n + sub_m;
    if (tot_m < 3 || tot_m > 16 || tot_m > herd::saw4::RowCaches::kMax) return false;
    try {
        auto* e = dynamic_cast<Qwen4*>(static_cast<Engine*>(engine_ptr));
        if (!e || !q4compressed(e) || !saw() || q4_fp16_kv_active(e)) return false;
        const int blk40_ring = q4_blk40_ring_rows(e, il);
        if (blk40_ring <= 0) return false;
        if (!e->rows_of_ || e->n_rows_of_ != tot_m) return false;
        if (il < 0 || il >= int(e->blocks_.size()) || il != e->n_layer_) return false;
        auto& b = e->blocks_[size_t(il)];
        if (b.gdn || e->head_dim_ != 256 || !q4_prep5in1_heads_ok(e->n_head_, e->n_kv_)) return false;
        if (tot_m > e->buf_rows_ || !e->at_ || !e->xn_ || !e->qg_ || !e->q_ || !e->kraw_ || !e->v_) return false;
        if (!b.wq.p || !b.wk.p || !b.wv.p || !b.q_norm.p || !b.k_norm.p) return false;
        for (int r = 0; r < tot_m; ++r) {
            int64_t f0 = 0;
            if (e->turns(e->rows_of_[r].pos, 1, &f0) != nullptr) return false;
        }
        herd::saw4::RowCaches skc{}, svc{};
        for (int r = 0; r < tot_m; ++r) {
            const auto c = q4cache(e, b, e->rows_of_[r].seq);
            if (!c.k || !c.ks || !c.v || !c.vs) return false;
            skc.codes[r] = c.k;
            skc.scales[r] = c.ks;
            svc.codes[r] = c.v;
            svc.scales[r] = c.vs;
        }
        const Dev* w3[]{&b.wq, &b.wk, &b.wv};
        float* y3[]{e->qg_, e->kraw_, e->v_};
        if (!e->lin_mixed(w3, y3, 3, tot_m)) {
            e->lin(b.wq, e->xn_, e->qg_, tot_m, e->xq_);
            e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, tot_m, e->xq_);
        }
        const int64_t ring_mask = int64_t(blk40_ring - 1);
        const size_t qg_stride = size_t(e->n_head_) * 512u;
        const size_t kv_stride = size_t(e->n_kv_) * 256u;
        const size_t qout_stride = size_t(e->n_head_) * 256u;
        herd::saw4::Q4IdxRowPtrs empty_idx{};
        for (int off = 0; off < tot_m; off += 8) {
            const int chunk = std::min(8, tot_m - off);
            herd::saw4::RowCaches c_skc{}, c_svc{};
            for (int r = 0; r < chunk; ++r) {
                c_skc.codes[r] = skc.codes[off + r];
                c_skc.scales[r] = skc.scales[off + r];
                c_svc.codes[r] = svc.codes[off + r];
                c_svc.scales[r] = svc.scales[off + r];
            }
            herd::saw4::q4_prep_5in1_rows_host_musa(
                e->qg_ + size_t(off) * qg_stride,
                e->kraw_ + size_t(off) * kv_stride,
                e->v_ + size_t(off) * kv_stride,
                fp(b.q_norm), fp(b.k_norm),
                e->q_ + size_t(off) * qout_stride,
                c_skc, c_svc, nullptr, nullptr, empty_idx, 0,
                e->n_rot_, e->theta_scale_, e->rms_eps_, chunk, e->at_ + 2 * off, e->st_,
                e->n_head_, e->n_kv_, 0, ring_mask);
        }
        *out_any_sparse = false;
        return true;
    } catch (...) {
        return false;
    }
}

void herd_q4_drw2b_saw4_ring_attend_sub_impl(
    void* engine_ptr, int il, int sub_m, bool /*any_sparse*/) {
    auto* e = dynamic_cast<Qwen4*>(static_cast<Engine*>(engine_ptr));
    if (!e || il < 0 || il >= int(e->blocks_.size()) || !e->rows_of_ || sub_m < 1 ||
        sub_m > herd::turbo3::Turbo3Seqs::kMax || e->n_rows_of_ != sub_m) {
        fail("herd_q4_drw2b_saw4_ring_attend_sub: invalid engine, layer, or sub_m");
    }
    const int blk40_ring = q4_blk40_ring_rows(e, il);
    const int blk40_win = q4_blk40_window_rows(e, il);
    if (blk40_ring <= 0) fail("herd_q4_drw2b_saw4_ring_attend_sub: blk40_ring inactive");
    auto& b = e->blocks_[size_t(il)];
    const auto* at = e->at_;
    const int dim = e->head_dim_;
    const size_t hq = size_t(e->n_head_) * size_t(dim);
    const float scale = e->attn_scale_;
    const auto row_room = [&](int64_t pos, int m) {
        const auto bound = std::exchange(e->pos_, pos);
        const int room = e->room(m);
        e->pos_ = bound;
        return room;
    };
    herd::turbo3::Turbo3Seqs seqs{};
    float* score_at = e->score_;
    size_t score_used = 0;
    for (int i = 0; i < sub_m; ++i) {
        const auto& r = e->rows_of_[i];
        const auto c = q4cache(e, b, r.seq);
        const int sized = row_room(r.pos, 1);
        const int eff_sized = blk40_win > 0 ? std::min(sized, blk40_win) : sized;
        const size_t floats = q4_row_floats(e, 1, eff_sized);
        if (score_used + floats > e->score_floats_) {
            fail("herd_q4_drw2b_saw4_ring_attend_sub: score scratch overflow");
        }
        auto& row = seqs.row[seqs.n++];
        row = {};
        row.q = e->q_ + size_t(i) * hq;
        row.out = e->att_ + size_t(i) * hq;
        row.k_codes = c.k;
        row.k_scales = c.ks;
        row.v_blocks = reinterpret_cast<const uint8_t*>(c.v);
        row.v_scales = c.vs;
        row.codec = KvCodec::kSaw4K4V;
        row.at = at + 2 * i;
        row.keys = eff_sized;
        row.tokens = 1;
        row.window = blk40_win;
        row.ring = blk40_ring;
        row.score_stride = int(floats / size_t(e->n_head_));
        row.score = score_at;
        score_at += floats;
        score_used += floats;
    }
    if (seqs.n) herd::turbo3::attend_seqs_turbo3(seqs, dim, e->n_head_, e->n_kv_, scale, e->st_);
    q4project_out(e, b, sub_m);
}

// Wave X9-B1: Merged DRW2B (DRWB hit rows + DRBT sub rows) FP16 QSA prep + attend split.
// Layout: e->rows_of_[0 .. hit_n - 1] = hit rows (KV + idx_k commit only),
//         e->rows_of_[hit_n .. hit_n + sub_m - 1] = sub rows (KV + idx_k + Q + optional idx_q + attend).
extern "C" __attribute__((visibility("default"))) bool herd_q4_drw2b_prep_all(
    void* engine_ptr, int il, int hit_n, int sub_m, bool* out_any_sparse) noexcept {
    if (out_any_sparse) *out_any_sparse = false;
    if (!engine_ptr || !out_any_sparse || !original_q4attn || !original_q4store) return false;
    if (hit_n < 1 || hit_n > 8 || sub_m < 2 || sub_m > 8) return false;
    const int tot_m = hit_n + sub_m;
    if (tot_m < 3 || tot_m > 16 || tot_m > herd::qsa_fp16::Fp16RowCaches::kMax) return false;
    try {
        auto* e = dynamic_cast<Qwen4*>(static_cast<Engine*>(engine_ptr));
        if (!e || !q4compressed(e) || !saw()) return false;
        if (!q4_fp16_kv_active(e)) {
            extern __attribute__((weak)) bool herd_q4_drw2b_saw4_ring_prep_all_impl(
                void*, int, int, int, bool*) noexcept;
            if (herd_q4_drw2b_saw4_ring_prep_all_impl) {
                return herd_q4_drw2b_saw4_ring_prep_all_impl(engine_ptr, il, hit_n, sub_m, out_any_sparse);
            }
            return false;
        }
        if (!e->rows_of_ || e->n_rows_of_ != tot_m) return false;
        if (il < 0 || il >= int(e->blocks_.size()) || il != e->n_layer_) return false;
        auto& b = e->blocks_[size_t(il)];
        if (b.gdn || e->head_dim_ != 256 || !q4_prep5in1_heads_ok(e->n_head_, e->n_kv_)) return false;
        if (tot_m > e->buf_rows_ || !e->at_ || !e->xn_ || !e->qg_ || !e->q_ || !e->kraw_ || !e->v_) return false;
        if (!b.wq.p || !b.wk.p || !b.wv.p || !b.q_norm.p || !b.k_norm.p) return false;

        constexpr bool qsa_5in1_on = true;
        constexpr bool qsa_sparse_fused_prep_on = true;
        if (!qsa_5in1_on) return false;

        // Draft block must never have a hot-tail arena or multimodal 3D M-RoPE axes on any row.
        // NOTE: NEVER check `e->axes_` (permanent dmalloc buffer allocated in alloc_caches, always non-null on GPU!).
        for (int r = 0; r < tot_m; ++r) {
            uint16_t *hk = nullptr, *hv = nullptr;
            if (q4_hot_tail_ptrs(e, il, e->rows_of_[r].seq, hk, hv)) return false;
            int64_t f0 = 0;
            if (e->turns(e->rows_of_[r].pos, 1, &f0) != nullptr) return false;
        }

        const auto row_room = [&](int64_t pos, int m) {
            const auto bound = std::exchange(e->pos_, pos);
            const int room = e->room(m);
            e->pos_ = bound;
            return room;
        };

        // Determine sparse mode strictly from sub rows [hit_n .. tot_m - 1] (hit rows only commit KV + idx_k).
        bool any_sparse = false;
        if (b.idx_block > 0) {
            for (int r = hit_n; r < tot_m; ++r) {
                if (row_room(e->rows_of_[r].pos, 1) > e->qsa_dense_limit(b.idx_block)) {
                    any_sparse = true;
                    break;
                }
            }
        }
        if (any_sparse && !qsa_sparse_fused_prep_on) return false;

        if (b.idx_block > 0) {
            if (e->idx_dim_ != 128 || b.idx_block > 31 || !b.idx_k_proj.p || !b.idx_k_norm.p ||
                !b.idx_raw_ring || !b.idx_pool || !e->idx_kraw_) {
                return false;
            }
            if (any_sparse && (!b.idx_q_proj.p || !b.idx_q_norm.p || !e->idx_qraw_ || !e->idx_q_)) {
                return false;
            }
        }

        // Preserve HachiWare / sealed-bank bypass parity with q4attn() and herd_q4_drw2_prep_pair().
        if (providers[1]) {
            const auto& hcfg = bh::q4_hachi_cfg();
            if (hcfg.enabled) {
                const auto it = bh::states().find(e);
                const auto* st_ptr = (it != bh::states().end()) ? &it->second : nullptr;
                for (int r = hit_n; r < tot_m; ++r) {
                    const int seq = e->rows_of_[r].seq;
                    if (bh::images(*e, seq).empty() && e->rows_of_[r].pos >= hcfg.min_seal_keys) {
                        if (!e->recording_ || e->direct_) return false;
                        if (st_ptr) {
                            const auto info = visit(e, Model::qwen4, seq, il, 0, il);
                            if (auto sit = st_ptr->slots.find(bh::slot_key(info));
                                sit != st_ptr->slots.end() && sit->second.qwen_bank.sealed) {
                                return false;
                            }
                        }
                    }
                }
            }
        }

        herd::qsa_fp16::Fp16RowCaches fkc{}, fvc{};
        herd::qsa_fp16::Fp16IdxRowPtrs idx_rows{};
        for (int r = 0; r < tot_m; ++r) {
            const int seq = e->rows_of_[r].seq;
            const Cache c = q4cache(e, b, seq);
            if (!c.k || !c.v) return false;
            fkc.ptr[r] = reinterpret_cast<uint16_t*>(c.k);
            fvc.ptr[r] = reinterpret_cast<uint16_t*>(c.v);
            if (b.idx_block > 0) {
                idx_rows.raw_ring[r] = static_cast<float*>(e->seq_buf(seq, b.idx_raw_ring));
                idx_rows.pool[r] = static_cast<float*>(e->seq_buf(seq, b.idx_pool));
                if (!idx_rows.raw_ring[r] || !idx_rows.pool[r]) return false;
            }
        }

        bool rows_idx_done = false;
        bool rows_qkv_done = false;
        if (b.idx_block > 0) {
            if (any_sparse) {
                const Dev* w5[]{&b.wq, &b.wk, &b.wv, &b.idx_q_proj, &b.idx_k_proj};
                float* y5[]{e->qg_, e->kraw_, e->v_, e->idx_qraw_, e->idx_kraw_};
                if (e->lin_mixed(w5, y5, 5, tot_m)) rows_idx_done = rows_qkv_done = true;
            } else {
                const Dev* w4[]{&b.wq, &b.wk, &b.wv, &b.idx_k_proj};
                float* y4[]{e->qg_, e->kraw_, e->v_, e->idx_kraw_};
                if (e->lin_mixed(w4, y4, 4, tot_m)) rows_idx_done = rows_qkv_done = true;
            }
        }
        if (!rows_qkv_done) {
            const Dev* w3[]{&b.wq, &b.wk, &b.wv};
            float* y3[]{e->qg_, e->kraw_, e->v_};
            rows_qkv_done = e->lin_mixed(w3, y3, 3, tot_m);
        }
        if (!rows_qkv_done) {
            e->lin(b.wq, e->xn_, e->qg_, tot_m, e->xq_);
            e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, tot_m, e->xq_);
        }
        if (b.idx_block > 0 && !rows_idx_done) {
            if (any_sparse) {
                e->lin_pair(b.idx_q_proj, b.idx_k_proj, e->xn_, e->idx_qraw_, e->idx_kraw_, tot_m, nullptr);
            } else {
                e->lin(b.idx_k_proj, e->xn_, e->idx_kraw_, tot_m, nullptr);
            }
        }

        const auto* at = e->at_;
        const bool fuse_idx_q = (b.idx_block > 0 && any_sparse && e->idx_dim_ == 128 && e->idx_heads_ > 0);
        herd::qsa_fp16::q4_prep_fp16_rows_host_musa(
            e->qg_, e->kraw_, e->v_, fp(b.q_norm), fp(b.k_norm), e->q_,
            fkc, fvc,
            b.idx_block > 0 ? e->idx_kraw_ : nullptr,
            b.idx_block > 0 ? fp(b.idx_k_norm) : nullptr,
            idx_rows, b.idx_block, e->n_rot_, e->theta_scale_, e->rms_eps_, tot_m, at, e->st_,
            e->n_head_, e->n_kv_,
            fuse_idx_q ? e->idx_qraw_ : nullptr,
            fuse_idx_q ? fp(b.idx_q_norm) : nullptr,
            fuse_idx_q ? e->idx_q_ : nullptr,
            fuse_idx_q ? e->idx_heads_ : 0);

        if (b.idx_block > 0 && any_sparse && !fuse_idx_q && e->idx_heads_ > 0) {
            const size_t iq = size_t(e->idx_heads_) * size_t(e->idx_dim_);
            head_norm_rope_rows(e->idx_qraw_ + size_t(hit_n) * iq, e->idx_dim_, fp(b.idx_q_norm),
                                e->idx_q_ + size_t(hit_n) * iq, e->idx_dim_,
                                e->idx_heads_, e->n_rot_, e->theta_scale_, sub_m, e->rms_eps_,
                                e->st_, e->sections_, at + 2 * hit_n + 1);
        }
        *out_any_sparse = any_sparse;
        return true;
    } catch (...) {
        return false;
    }
}

extern "C" __attribute__((visibility("default"))) void herd_q4_drw2b_attend_sub(
    void* engine_ptr, int il, int sub_m, bool any_sparse) {
    auto* e = dynamic_cast<Qwen4*>(static_cast<Engine*>(engine_ptr));
    if (!e || il < 0 || il >= int(e->blocks_.size()) || !e->rows_of_ || sub_m < 1 ||
        sub_m > herd::qsa_fp16::Fp16RowCaches::kMax || e->n_rows_of_ != sub_m) {
        fail("herd_q4_drw2b_attend_sub: invalid engine, layer, or sub_m");
    }
    if (!q4_fp16_kv_active(e)) {
        extern __attribute__((weak)) void herd_q4_drw2b_saw4_ring_attend_sub_impl(
            void*, int, int, bool);
        if (herd_q4_drw2b_saw4_ring_attend_sub_impl) {
            herd_q4_drw2b_saw4_ring_attend_sub_impl(engine_ptr, il, sub_m, any_sparse);
            return;
        }
        fail("herd_q4_drw2b_attend_sub: FP16 KV inactive");
    }
    auto& b = e->blocks_[size_t(il)];
    const auto* at = e->at_;
    const int dim = e->head_dim_;
    const size_t hq = size_t(e->n_head_) * size_t(dim);
    const float scale = e->attn_scale_;
    const auto row_room = [&](int64_t pos, int m) {
        const auto bound = std::exchange(e->pos_, pos);
        const int room = e->room(m);
        e->pos_ = bound;
        return room;
    };

    bool row_sparse[herd::qsa_fp16::Fp16RowCaches::kMax]{};
    herd::qsa_fp16::Fp16RowCaches fkc{}, fvc{};
    int dense_rows = 0;
    size_t score_need = 0;
    for (int i = 0; i < sub_m; ++i) {
        const auto& r = e->rows_of_[i];
        const auto c = q4cache(e, b, r.seq);
        fkc.ptr[i] = reinterpret_cast<uint16_t*>(c.k);
        fvc.ptr[i] = reinterpret_cast<uint16_t*>(c.v);
        const int room = row_room(r.pos, 1);
        const bool is_sp = (any_sparse && b.idx_block > 0 && room > e->qsa_dense_limit(b.idx_block));
        row_sparse[i] = is_sp;
        if (!is_sp) {
            ++dense_rows;
            const int sp = herd::qsa_fp16::calc_fp16_splits(std::max(1, room), herd::qsa_fp16::kFp16MaxSplits);
            score_need += size_t(e->n_head_) * size_t(sp) * size_t(herd::qsa_fp16::kFp16RecordFloats);
        }
    }

    bool ph128_done = false;
    if (dense_rows > 0 && at && sub_m <= herd::qsa_fp16::Fp16Seqs::kMax && score_need <= e->score_floats_) {
        herd::qsa_fp16::Fp16Seqs fseqs{};
        float* score_at = e->score_;
        for (int i = 0; i < sub_m; ++i) {
            if (row_sparse[i]) continue;
            const auto& r = e->rows_of_[i];
            const int keys1 = row_room(r.pos, 1);
            auto& row = fseqs.row[fseqs.n++];
            row = {};
            row.q = e->q_ + size_t(i) * hq;
            row.out = e->att_ + size_t(i) * hq;
            row.k_fp16 = fkc.ptr[i];
            row.v_fp16 = fvc.ptr[i];
            row.at = at + 2 * i;
            row.keys = keys1;
            row.tokens = 1;
            row.row_base = i;
            const int sp = herd::qsa_fp16::calc_fp16_splits(
                std::max(1, row.max_room()), herd::qsa_fp16::kFp16MaxSplits);
            const size_t stride = size_t(sp) * size_t(herd::qsa_fp16::kFp16RecordFloats);
            row.score = score_at;
            row.score_stride = int(stride);
            score_at += size_t(e->n_head_) * stride;
        }
        if (fseqs.n) {
            const bool use_ph128 = (!any_sparse && dense_rows == sub_m && q4_can_perhead128_wo(e, b, sub_m));
            herd::qsa_fp16::attend_fp16_seqs_musa(
                fseqs, e->n_head_, e->n_kv_, scale, e->st_,
                use_ph128 ? e->qg_ : nullptr,
                use_ph128 ? e->q8_ : nullptr,
                use_ph128 ? sub_m : 0,
                use_ph128 ? &ph128_done : nullptr);
            if (ph128_done) {
                herd_imma_arm_pending_perhead128(e->att_, e->q8_, int(b.wo.n_in), sub_m, e->st_);
            }
        }
        if (any_sparse) {
            for (int i = 0; i < sub_m; ++i) {
                if (!row_sparse[i]) continue;
                const auto& r = e->rows_of_[i];
                auto* pool = b.idx_block > 0 ? static_cast<float*>(e->seq_buf(r.seq, b.idx_pool)) : nullptr;
                const auto c = q4cache(e, b, r.seq);
                const int room = row_room(r.pos, 1);
                q4apply(e, b, c, r.seq, il, i, r.pos, 1, at + 2 * i, room, pool,
                        pool && room > e->qsa_dense_limit(b.idx_block), true, false);
            }
        }
    } else {
        for (int i = 0; i < sub_m; ++i) {
            const auto& r = e->rows_of_[i];
            auto* pool = b.idx_block > 0 ? static_cast<float*>(e->seq_buf(r.seq, b.idx_pool)) : nullptr;
            const auto c = q4cache(e, b, r.seq);
            const int room = row_room(r.pos, 1);
            q4apply(e, b, c, r.seq, il, i, r.pos, 1, at ? (at + 2 * i) : nullptr, room, pool,
                    row_sparse[i] && pool != nullptr, true, false);
        }
    }
    if (ph128_done) e->lin(b.wo, e->att_, e->ao_, sub_m);
    else q4project_out(e, b, sub_m);
}

// Retired sibling-tree C ABI exports (preserved as no-op/false stubs for ABI linkage).
extern "C" __attribute__((visibility("default"))) bool herd_q4_fp16_sibling_tree_enabled() noexcept {
    return false;
}

extern "C" __attribute__((visibility("default"))) bool herd_q4_fp16_sibling_tree_supported(
    const void*, int) noexcept {
    return false;
}

extern "C" __attribute__((visibility("default"))) bool herd_q4_fp16_sibling_tree_arm(
    void*, int, int64_t) noexcept {
    return false;
}

extern "C" __attribute__((visibility("default"))) void herd_q4_fp16_sibling_tree_disarm(
    void*) noexcept {
}

extern "C" __attribute__((visibility("default"))) bool herd_q4_fp16_sibling_tree_prep(
    void*, int, int64_t, int) noexcept {
    return false;
}

extern "C" __attribute__((visibility("default"))) bool herd_q4_fp16_sibling_tree_store(
    const float*, const float*,
    uint16_t*, uint16_t*,
    int, int64_t, int,
    const long long*, const long long*, void*) noexcept {
    return false;
}

extern "C" __attribute__((visibility("default"))) bool herd_q4_fp16_sibling_tree_attend_dense(
    const float*, const uint16_t*, const uint16_t*,
    float*, int, int,
    int64_t, int, float, void*,
    float*, int, const long long*, int,
    const float*, void*, bool* out_ph128_done) noexcept {
    if (out_ph128_done) *out_ph128_done = false;
    return false;
}

extern "C" __attribute__((visibility("default"))) bool herd_q4_fp16_sibling_tree_compact_kv(
    void*, int64_t, int) noexcept {
    return false;
}
#endif

namespace herd::hachi {
void prepare_batch_step(strata::poly::Engine& engine, const int* slots, int count, const int32_t*);
}
#if defined(__MUSA_BUILD__)
extern "C" bool herd_grouped_moe_owns_step4_hot_tail() noexcept __attribute__((weak));
#endif
namespace {
using BatchStep = void (*)(Engine*, const int*, const int32_t*, int, const int32_t*);
BatchStep original_batch_step = nullptr;
void batch_step_cuda(Engine* e, const int* seqs, const int32_t* tokens, int n, const int32_t* guesses) {
    herd::turbo_kv::b1_vmm::validate_batch_step(e, seqs, n);
#if defined(__MUSA_BUILD__)
    // Wave M10-R4B (Bug #1): When grouped-moe's musa_sym_pp_step4 hook is active, defer hot_tail
    // prepare_single vs prepare_batch routing to musa_sym_pp_step4/step3 so single-slot BGEN tail-off
    // is NOT poisoned into ColdAhead -> 4-bit FP16 downgrade!
    const bool step4_owned =
        (herd_grouped_moe_owns_step4_hot_tail && herd_grouped_moe_owns_step4_hot_tail());
    if (!step4_owned && e && !e->in_step_ && seqs && n > 0) {
        herd_q4_hot_tail_prepare_batch(e, seqs, n);
    }
#endif
    if (providers[1] && !e->in_step_)
        herd::hachi::prepare_batch_step(*e, seqs, n, guesses);
    original_batch_step(e, seqs, tokens, n, guesses);
}

int register_seams() {
    if (layout == KvLayout::native) return 0;
    struct Seam { const char* symbol; void* replacement; void** original; };
    static void* unused[22]{};
#define HOOK(symbol, replacement, original) {symbol,herd::raw(replacement),reinterpret_cast<void**>(&original)}
    const int cache_seam = herd::qwen35_cache::register_allocator(
        "turboquant-kv", herd::qwen35_cache::kAllocSymbol, &qalloc_kv, true);
    const int q4_cache_seam = herd::qwen4_cache::register_allocator("turboquant-kv", &q4alloc);
    const Seam seams[]{
        HOOK("_ZN6strata4poly6Qwen3513load_geometryEv",&qgeometry,original_qgeometry),
        HOOK("_ZN6strata4poly6Qwen3510attn_storeERNS1_5BlockEli",&qstore,unused[1]),
        HOOK("_ZN6strata4poly6Qwen354attnERNS1_5BlockEili",&qattn,unused[2]),
        HOOK("_ZN6strata4poly6Qwen3515attn_block_passERNS1_5BlockEili",&qblock,unused[3]),
        HOOK("_ZN6strata4poly6Qwen359attn_rowsERNS1_5BlockEii",&qrows,unused[4]),
        HOOK("_ZNK6strata4poly6Qwen3514card_row_bytesEv",&row_bytes<Qwen35>,unused[5]),
        HOOK("_ZN6strata4poly6Qwen3514save_card_rowsEllPh",&save_rows<Qwen35>,unused[6]),
        HOOK("_ZN6strata4poly6Qwen3514load_card_rowsEPKhllll",&load_rows<Qwen35>,unused[7]),
        HOOK("_ZN6strata4poly6Qwen3514prefetch_layerEii",&qprefetch,unused[8]),
        HOOK("_ZN6strata4poly5Qwen413load_geometryEv",&q4geometry,original_q4geometry),
        HOOK("_ZNK6strata4poly5Qwen48head_keyEii",&q4_head_key,original_q4_head_key),
        HOOK("_ZN6strata4poly5Qwen44attnERNS1_5BlockEili",&q4attn,original_q4attn),
        HOOK("_ZN6strata4poly5Qwen410attn_storeERNS1_5BlockElib",&q4store,original_q4store),
        HOOK("_ZN6strata4poly5Qwen414idx_store_poolERNS1_5BlockEli",&q4_idx_store_pool_hook,original_q4_idx_store_pool),
        HOOK("_ZNK6strata4poly5Qwen414card_row_bytesEv",&q4row_bytes,original_q4row_bytes),
        HOOK("_ZN6strata4poly5Qwen414save_card_rowsEllPh",&q4save,original_q4save),
        HOOK("_ZN6strata4poly5Qwen414load_card_rowsEPKhllll",&q4load,original_q4load),
        HOOK("_ZN6strata4poly7Lfm2Moe13load_geometryEv",&lfgeometry,original_lfgeometry),
        HOOK("_ZN6strata4poly7Lfm2Moe12alloc_cachesEv",&lfalloc,unused[13]),
        HOOK("_ZN6strata4poly7Lfm2Moe4attnERNS1_5BlockEli",&lfattn,unused[14]),
        HOOK("_ZN6strata4poly7Lfm2Moe9attn_rowsERNS1_5BlockEi",&lmrows,unused[15]),
        HOOK("_ZNK6strata4poly7Lfm2Moe14card_row_bytesEv",&row_bytes<Lfm2Moe>,unused[16]),
        HOOK("_ZN6strata4poly7Lfm2Moe14save_card_rowsEllPh",&save_rows<Lfm2Moe>,unused[17]),
        HOOK("_ZN6strata4poly7Lfm2Moe14load_card_rowsEPKhllll",&load_rows<Lfm2Moe>,unused[18]),
        HOOK("_ZN6strata4poly8Inkling212alloc_cachesEv",&ialloc,unused[9]),
        HOOK("_ZNK6strata4poly8Inkling214card_row_bytesEv",&row_bytes<Inkling2>,unused[10]),
        HOOK("_ZN6strata4poly8Inkling214save_card_rowsEllPh",&save_rows<Inkling2>,unused[11]),
        HOOK("_ZN6strata4poly8Inkling214load_card_rowsEPKhllll",&load_rows<Inkling2>,unused[12]),
        HOOK("_ZN6strata4poly8Inkling210layer_headERNS0_5LayerEii",&ihead,original_ihead),
        HOOK("_ZN6strata4poly7ink_qkvERKNS0_6InkQkvEPv",&iqkv,original_iqkv),
        HOOK("_ZN6strata4poly11ink_qkv_winERKNS0_6InkQkvEiPfS4_mjPv",&iqkv_win,original_iqkv_win),
        HOOK("_ZN6strata4poly12ink_qkv_rowsERKNS0_6InkQkvERKNS0_10InkQkvRowsEiPv",&iqkv_rows,original_iqkv_rows),
        HOOK("_ZN6strata4poly9ink_clipsERKNS0_8InkClipsEPv",&iclips,original_iclips),
        HOOK("_ZN6strata4poly10ink_attendERKNS0_7InkAttnEPv",&iattn,original_iattn),
        HOOK("_ZN6strata4poly15ink_attend_rowsERKNS0_7InkAttnERKNS0_11InkAttnRowsEPv",&iattn_rows,original_iattn_rows),
        HOOK("_ZN6strata4poly16ink_attend_batchERKNS0_7InkAttnEPv",&iattn_batch,original_iattn_batch),
        HOOK("_ZN6strata4poly6Engine5coverEl",&cover,original_cover),
        HOOK("_ZN6strata4poly6Engine7trim_kvEl",&trim_kv_cuda,original_trim_kv),
        HOOK("_ZN6strata4poly6Engine3runEPKii",&run,original_run),
        HOOK("_ZN6strata4poly6Engine4keepEi",&keep,original_keep),
        HOOK("_ZN6strata4poly6Engine4stepEPKiS3_iS3_",&batch_step_cuda,original_batch_step),
        HOOK("_ZN6strata4poly6Engine5resetEv",&reset,original_reset),
        HOOK("_ZN6strata4poly6Engine10load_stateEPKhl",&load_state,original_load_state),
        HOOK("_ZN6strata4poly6Engine8copy_seqEii",&copy_seq,original_copy_seq),
        HOOK("_ZN6strata4poly6EngineD2Ev",&destroy,original_destroy),
    };
#undef HOOK
    for (const auto& seam:seams) {
        void* target=herd::resolve(seam.symbol);
        if (!target) {
            std::fprintf(stderr,"turboquant-kv: required CUDA seam %s not found\n",seam.symbol);
            std::abort();
        }
        if (!herd::add_for("turboquant-kv",seam.symbol,target,seam.replacement,seam.original,nullptr))
            fail("failed to register CUDA seam");
    }
    return cache_seam + q4_cache_seam + std::size(seams);
}
} // namespace
namespace herd::hachi {
bool plan_batch_graph(strata::poly::Engine& base, const strata::poly::Engine::Row* rows, int count, int slots,
                      std::vector<int>& key) {
    auto* q4 = dynamic_cast<strata::poly::Qwen4*>(&base);
    if (!q4 || !saw() || !providers[1] || !q4compressed(q4)) return false;
    static const auto base_cfg = bh::qh::parse_config_from_env();
    auto cfg = base_cfg;
    if (!cfg.enabled) return false;
    auto& e = *q4;
    if (!q4_prep5in1_heads_ok(e.n_head_, e.n_kv_) || e.head_dim_ != 256 || slots < 1 || slots > 8 ||
        count < slots || count > std::min(e.rows_, std::min(16, slots + 8))) return false;
    int groups = 0;
    for (int i = 0; i < count; ++groups) i += causal_rows(rows, i, count);
    if (groups != slots) return false;
    auto& state = bh::states()[&e];
    auto& graph = state.q4_batch_graph;
    if (!graph.host) {
        const size_t bytes = sizeof(bh::BatchAttnLayer) * size_t(e.n_attn_);
        graph.host = static_cast<bh::BatchAttnLayer*>(e.hmalloc(bytes, "Qwen4 cohort attention plans"));
        graph.device = static_cast<bh::BatchAttnLayer*>(e.dmalloc(bytes, "Qwen4 cohort attention plans"));
        graph.launch.resize(e.blocks_.size());
    }
    const size_t score_cells = e.score_floats_;
    graph.slots = slots;
    key.push_back(slots);
    int layers = 0;
    for (int il = e.lo_; il < e.hi_; ++il) {
        auto& b = e.blocks_[size_t(il)];
        if (!e.runs(il) || b.gdn) continue;
        auto& plan = graph.host[layers];
        auto& shape = graph.launch[size_t(il)];
        plan = {};
        shape = {};
        shape.plan_index = layers++;
        bh::qh::DecodeSlot sealed[8]{};
        int compact_count = 0, max_room = 0, sparse_slots = 0;
        size_t dense_cells = 0, largest = 0;
        herd::turbo3::Turbo3SeqsRow* wide = nullptr;
        for (int i = 0, s = 0, m; i < count; i += m, ++s) {
            const auto& r = rows[i];
            m = causal_rows(rows, i, count);
            if (!bh::images(e, unsigned(r.seq)).empty()) return false;
            const auto pos = e.pos_;
            e.pos_ = r.pos;
            const int launch_room = e.room(4);
            e.pos_ = pos;
            const int blk40_ring = q4_blk40_ring_rows(&e, il);
            const int blk40_win = q4_blk40_window_rows(&e, il);
            const int eff_launch_room = blk40_win > 0 ? std::min(launch_room, blk40_win) : launch_room;
            const bool slot_sparse = (blk40_ring == 0 && b.idx_block > 0 && launch_room > e.qsa_dense_limit(b.idx_block));
#if !defined(__MUSA_BUILD__)
            if (slot_sparse) return false;
#endif
            const auto kv = q4cache(&e, b, r.seq);
            for (int j = i; j < i + m; ++j) {
                plan.k.codes[j] = kv.k;
                plan.k.scales[j] = kv.ks;
                plan.v.codes[j] = kv.v;
                plan.v.scales[j] = kv.vs;
            }
#if defined(__MUSA_BUILD__)
            if (slot_sparse) {
                ++sparse_slots;
                continue;
            }
#endif
            const auto info = visit(&e, Model::qwen4, r.seq, il, 0, il);
            const auto sit = state.slots.find(bh::slot_key(info));
            const bh::qh::LayerState* bank = (blk40_ring == 0 && sit != state.slots.end() && sit->second.qwen_bank.sealed)
                ? &sit->second.qwen_bank : nullptr;
            auto& out = bank ? sealed[compact_count++].rows : plan.dense[s];
            out = {};
            const size_t hq = size_t(e.n_head_) * size_t(e.head_dim_);
            out.q = e.q_ + size_t(i) * hq;
            out.out = e.att_ + size_t(i) * hq;
            out.k_codes = kv.k;
            out.k_scales = kv.ks;
            out.v_blocks = reinterpret_cast<const uint8_t*>(kv.v);
            out.v_scales = kv.vs;
            out.at = e.at_ + 2 * i;
            out.tokens = m;
            e.pos_ = r.pos;
            saw_rooms(e, out, m);
            e.pos_ = pos;
            if (blk40_ring > 0) {
                out.keys = std::min(out.keys, blk40_win);
                if (out.second_room > 0) {
                    out.second_room = std::min(out.second_room, blk40_win);
                    if (out.second_room == out.keys) out.second_room = 0;
                }
                out.window = blk40_win;
                out.ring = blk40_ring;
            }
            out.codec = KvCodec::kSaw4K4V;
            if (bank) {
                sealed[compact_count - 1].seal = bank;
                continue;
            }
            if (out.keys <= 128) return false;
            const auto cells = q4_row_floats(&e, m, out.max_room());
            out.score_stride = int(cells / size_t(e.n_head_));
            dense_cells += cells;
            if (cells > largest) { largest = cells; wide = &out; }
            max_room = std::max(max_room, eff_launch_room);
        }
#if defined(__MUSA_BUILD__)
        if (sparse_slots > 0) {
            if (sparse_slots != slots || slots > herd::saw4::Q4QsaScoreSeqs::kMax ||
                !e.qsa_sel_ids_ || !e.qsa_sel_count_ || e.qsa_sel_cap_ <= 0 ||
                b.idx_block <= 0 || b.idx_block > 31 || e.idx_dim_ != 128) return false;
            const size_t sel_splits = size_t(herd::turbo3::saw_split_count(e.qsa_sel_cap_));
            const size_t att_need = size_t(count) * size_t(e.n_head_) * sel_splits * 258u;
            if (att_need > e.score_floats_) return false;
            size_t qsa_need = 0;
            for (int i2 = 0, m2; i2 < count; i2 += m2) {
                const auto& r2 = rows[i2];
                m2 = 1;
                while (i2 + m2 < count && rows[i2 + m2].seq == r2.seq) ++m2;
                if (!e.seq_buf(r2.seq, b.idx_pool)) return false;
                const auto saved_pos = e.pos_;
                e.pos_ = r2.pos;
                const int rm2 = e.room(m2);
                e.pos_ = saved_pos;
                qsa_need += size_t(m2) * size_t(std::max(1, rm2 / b.idx_block));
            }
            if (qsa_need > e.score_floats_) return false;
            shape.all_sparse = true;
            shape.dense_splits = 0;
            key.push_back(-1);
            continue;
        }
#endif
        if (dense_cells > score_cells) {
            const size_t stripe = size_t(wide->score_stride);
            const size_t tail = (dense_cells - score_cells + stripe - 1) / stripe;
            if (!state.q4_overflow_score || tail > size_t(e.n_head_) || tail * stripe > state.q4_overflow_floats)
                return false;
            wide->score_tail = state.q4_overflow_score;
            wide->tail_heads = int(tail);
        }
        float* score = e.score_;
        for (int s = 0; s < slots; ++s) {
            auto& row = plan.dense[s];
            if (!row.tokens) continue;
            row.score = score;
            score += size_t(e.n_head_ - row.tail_heads) * size_t(row.score_stride);
        }
        if (compact_count && !bh::qh::plan_decode_slots(sealed, compact_count, e.score_, score_cells,
                                                         e.st_, plan.compact, shape.compact, shape.compact_queries))
            return false;
        shape.dense_splits = max_room ? herd::turbo3::saw_split_count(max_room) : 0;
        key.push_back(shape.dense_splits);
        for (const int splits : shape.compact.splits) key.push_back(splits);
    }
    ck(cudaMemcpyAsync(graph.device, graph.host, sizeof(bh::BatchAttnLayer) * size_t(layers),
                       cudaMemcpyHostToDevice, cs(e.st_)), "Qwen4 cohort attention plan");
    bh::q4_batch_attn_graph = &graph;
    return true;
}

void clear_batch_graph() { bh::q4_batch_attn_graph = nullptr; }

bool multi_draft_active_v2(const strata::poly::Engine& base) {
    const auto* e = dynamic_cast<const strata::poly::Qwen4*>(&base);
    static const auto base_cfg = bh::qh::parse_config_from_env();
    return e && saw() && providers[1] && base_cfg.enabled && q4compressed(e) &&
        e->opt_.batch && e->rows_ >= 4 && q4_prep5in1_heads_ok(e->n_head_, e->n_kv_) && e->head_dim_ == 256;
}

void prepare_batch_step_v2(strata::poly::Engine& engine, const int* slots, int count, uint32_t offers_packed) {
    auto* e = dynamic_cast<strata::poly::Qwen4*>(&engine);
    if (!e || !providers[1] || !q4compressed(e) || (e->n_kv_ != 1 && e->n_kv_ != 2) || e->recording_ || count <= 0) return;
    auto cfg = bh::q4_hachi_cfg();
    if (!cfg.enabled) return;
    if (count > std::min({8, e->rows_, e->sequences()}) || !e->step_seqs_.empty()) return;
    int rows = count;
    for (int i = 0; i < count; ++i) {
        const int slot = slots[i];
        const int m = 1 + int((offers_packed >> (2 * i)) & 3u);
        if (slot < 0 || slot >= e->sequences() || std::count(slots, slots + i, slot)) return;
        const int64_t pos = slot == e->bound() ? e->pos_ : e->seqs_[size_t(slot)].pos;
        if (pos < 0 || pos > e->opt_.max_context - m) return;
        rows += m - 1;
    }
    if (rows > std::min(16, e->rows_) || rows - count > 8) return;
    std::vector<int> seal_seqs;
    std::vector<int64_t> seal_ends;
    seal_seqs.reserve(size_t(count));
    seal_ends.reserve(size_t(count));
    auto& state = bh::states()[e];
    for (int i = 0; i < count; ++i) {
        const int seq = slots[i];
        const int64_t pos = seq == e->bound() ? e->pos_ : e->seqs_[size_t(seq)].pos;
        if (pos >= 16384) {
            state.prompts.erase(unsigned(seq));
            for (int il = 0; il < int(e->blocks_.size()); ++il) {
                const auto info = visit(e, Model::qwen4, seq, il, 0, il);
                if (auto sit = state.slots.find(bh::slot_key(info)); sit != state.slots.end())
                    sit->second.qwen_index.reset();
            }
        }
        if (pos < cfg.min_seal_keys) continue;
        seal_seqs.push_back(seq);
        seal_ends.push_back(pos);
    }
    if (!seal_seqs.empty()) seal_qwen4_slots_cuda(e, seal_seqs.data(), seal_ends.data(), int(seal_seqs.size()));
    if (e->opt_.graphs && state.q4_sealed_recordings_stale) {
        state.q4_sealed_recordings_stale = false;
        e->drop_recordings();
    }
}

void prepare_batch_step(strata::poly::Engine& engine, const int* slots, int count, const int32_t* guesses) {
    uint32_t offers = 0;
    if (count < 1 || count > 8 || (guesses && !engine.steps_guesses())) return;
    if (guesses) for (int i = 0; i < count; ++i)
        if (guesses[i] >= 0) offers |= 1u << (2 * i);
    prepare_batch_step_v2(engine, slots, count, offers);
}
} // namespace herd::hachi

extern "C" __attribute__((visibility("default"))) int herd_q4_idx_pool_fmt(const void* engine_ptr) noexcept {
    if (!engine_ptr) return 0;
    return int(q4_idx_pool_fmt(static_cast<const strata::poly::Qwen4*>(engine_ptr)));
}

extern "C" __attribute__((visibility("default"))) void herd_q4_idx_store_pool_quant(
    const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, void* idx_pool,
    int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
    int64_t pos, int64_t turn0, int rows, float eps, int idx_pool_fmt, void* stream,
    const long long* at, const int32_t* block_axes) noexcept {
    herd::saw4::q4_idx_store_pool_quant(
        idx_kraw, w_k_norm, idx_raw_ring, idx_pool, idx_dim, idx_block, n_rot,
        theta_scale, sections, pos, turn0, rows, eps, idx_pool_fmt, stream, at, block_axes);
}

extern "C" __attribute__((visibility("default"))) void herd_q4_idx_store_pool_seqs_quant(
    const float* idx_kraw, const float* w_k_norm, float* const* raw_rings, void* const* pools,
    const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
    int sections, int rows, float eps, int idx_pool_fmt, void* stream) noexcept {
    herd::saw4::Q4IdxSeqsPtrs seqs{};
    const int m = std::min(rows, herd::saw4::Q4IdxSeqsPtrs::kMax);
    for (int i = 0; i < m; ++i) {
        seqs.raw_ring[i] = raw_rings[i];
        seqs.pool[i] = pools[i];
    }
    herd::saw4::q4_idx_store_pool_seqs_quant(
        idx_kraw, w_k_norm, seqs, at, idx_dim, idx_block, n_rot,
        theta_scale, sections, m, eps, idx_pool_fmt, stream);
}
HERD_MODULE(turboquant_kv,"turboquant-kv","Compressed Qwen35, Qwen4, 256-wide LFM2 and Inkling2 KV on CUDA",nullptr,false,
            preflight,register_seams,nullptr)
