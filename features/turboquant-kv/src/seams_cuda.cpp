#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include <herd/module.hpp>
#include <herd/patch.hpp>
#include <herd_kv/kv_extension.hpp>
#include <attention_gpu.hpp>
#include <bfla_prefill.hpp>
#include <hachi_gpu.hpp>
#include <hachi_ink_gpu.hpp>
#include <map>
#include <ink_kv_attention.hpp>
#include <inkling2.hpp>
#include <kv_storage_layout.hpp>
#include <qwen35.hpp>
#include <qwen4.hpp>
#include <lfm2moe.hpp>
#include <runtime.hpp>
#include <saw4_gpu.hpp>
#include <turbo3_gpu.hpp>
#include <turbo4_gpu.hpp>
#include <vmm_kv_plane.hpp>
#include <strata/poly/kernels.hpp>
#include <strata/kernels/native_mmvq.hpp>
#include <tuple>
#include <utility>

namespace {
using namespace strata::poly;
using namespace herd::kv;
using herd::turbo_kv::Planes;
using herd::turbo3::KvCodec;

KvLayout layout;
bool extensions_active();
const char* layout_name;
constexpr const char* extension_names[]{"HERD_BFLA", "HERD_HACHI"};
const ExtensionV2* providers[2]{};

[[noreturn]] void fail(const char* message) {
    throw std::runtime_error(std::string("turboquant-kv: ") + message);
}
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
    bool indexed = false, banked = false;
    uint64_t sealed = 0;
    std::unique_ptr<hi::Bank> bank;
    qb::LayerIndex qwen_index;
    qh::LayerState qwen_bank;
    const void* qwen_keys = nullptr;
};
struct ColdPlane {
    herd::vmm::VmmKvPlane plane;
    std::vector<uint8_t> backing;
    void restore(void* stream) {
        if (backing.empty()) return;
        if (!plane.ensure_mapped(0,backing.size()/plane.row_bytes(),stream)) fail("restore Inkling2 cold KV mapping");
        ck(cudaMemcpyAsync(plane.data(),backing.data(),backing.size(),cudaMemcpyHostToDevice,cs(stream)),"restore Inkling2 cold KV");
        ck(cudaStreamSynchronize(cs(stream)),"restore Inkling2 cold KV completion");
        backing.clear();
    }
    size_t punch(size_t end,void* stream) {
        if (!plane.punchable_bytes(0,end)) return 0;
        backing.resize(end*plane.row_bytes());
        ck(cudaMemcpy(backing.data(),plane.data(),backing.size(),cudaMemcpyDeviceToHost),"archive Inkling2 cold KV");
        const auto freed=plane.punch_hole(0,end,stream,true);
        if (!freed) backing.clear();
        return freed;
    }
};
struct State {
    bi::Index index;
    Buffer spans, work, query;
    uint64_t graph_epoch=1, bank_frontier=0, image_generation=0;
    bool graph_live=false, running=false, resealing=false;
    std::map<const void*,ColdPlane> planes;
    void restore(void* stream) { for (auto& [_,p]:planes) p.restore(stream); }
    std::map<std::pair<unsigned,unsigned>,Slot> slots;
};
std::map<void*,State>& states() {
    static std::map<void*,State> engines;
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
    if (!std::getenv("HERD_SEAM_TRACE")) return;
    static thread_local unsigned hits[2][2]{};
    if (hits[v.model==Model::inkling2][name[0]=='H']++ < 4)
        std::fprintf(stderr,"[herd] %s CUDA V2 %s attention visit=%u layer=%u\n",name,
                     v.model==Model::inkling2 ? "Inkling2" : "Qwen35",v.visit_slot,v.physical_layer);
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
    if (a.device_positions) {
        if (!hachi || a.query_rows.count!=1 || !s.graph_live || !slot.banked || static_cast<Engine*>(v.engine)->rows_of_ ||
            static_cast<Engine*>(v.engine)->windowed_) return Status::unsupported;
        bi::Attention args{a.query,a.relative,a.relative_bias,a.sink,a.sigmoid_gate,
            static_cast<const float*>(a.compressed.keys),static_cast<const float*>(a.compressed.values),
            a.output,nullptr,0,int(a.query_rows.first),1,int(a.heads),int(a.kv_heads),int(a.head_dim),
            int(a.relative_dim),int(a.relative_extent),static_cast<Engine*>(v.engine)->opt_.max_context,
            int(v.layout),a.device_positions,static_cast<Inkling2*>(v.engine)->score_,
            static_cast<Inkling2*>(v.engine)->score_n_};
        auto next=slot.bank_visit;
        next.commit_epoch.committed=end;
        ++next.commit_epoch.revision;
        if (auto r=slot.bank->advance(next);r!=bi::Result::ok) return status(r);
        slot.bank_visit=next;
        return status(slot.bank->attend(next,args,false,s.graph_epoch));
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
        if (!slot.bank) slot.bank=std::make_unique<hi::Bank>(cs(v.stream));
        if (slot.banked && changed) {
            if (auto r=slot.bank->on_image_change(next);r!=bi::Result::ok) return status(r);
        }
        if (auto r=reseal ? slot.bank->on_commit(next,args,false,{16,4,8}) : slot.bank->advance(next);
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
    // Long prompts use a bounded, shared 64/32-row summary shortlist.
    if (end>=2048) return status(s.index.attend(next,args,{1024,8.f,6.f,24},
        {inkling->score_,nullptr,inkling->score_n_},cs(v.stream)));
    // Each chunk still sees the complete causal prefix. Bound scratch by the
    // engine's existing arena rather than allocating rows * heads * context.
    const size_t per_row=size_t(end)*args.heads;
    const int chunk=int(std::min<size_t>(args.rows,inkling->score_n_/per_row));
    if (!chunk) return Status::unsupported;
    for (int first=0;first<args.rows;first+=chunk) {
        auto tile=args;
        const size_t head=size_t(first)*args.heads;
        tile.q+=head*args.head_dim;
        tile.r+=head*args.relative_dim;
        tile.sink+=head;
        tile.gate+=head*args.head_dim;
        tile.output+=head*args.head_dim;
        tile.first_position+=first;
        tile.rows=std::min(chunk,args.rows-first);
        if (const auto r=s.index.attend(next,tile,{128,8.f,6.f},{inkling->score_,nullptr},cs(v.stream));
            r!=bi::Result::ok) return status(r);
    }
    return Status::ok;
}
KvCodec codec(KvLayout l) {
    return l==KvLayout::saw4k4v ? KvCodec::kSaw4K4V : l==KvLayout::turbo4k3v ? KvCodec::kTurbo4K3V : KvCodec::kTurbo3V;
}
Status qwen_attention(const AttentionV2& a,bool hachi) {
    const auto& v=a.visit;
    auto* e=static_cast<Qwen35*>(static_cast<Engine*>(v.engine));
    if (a.device_positions || e->windowed_ || e->win_) return Status::unsupported;
    auto& s=states()[e];
    auto& slot=s.slots[slot_key(v)];
    const auto& c=a.compressed;
    auto* k=static_cast<const int8_t*>(c.keys);
    auto* values=static_cast<const uint8_t*>(c.values);
    const int first=a.query_rows.first, rows=a.query_rows.count, end=first+rows;
    const int width=a.kv_heads*a.head_dim;
    if (slot.qwen_keys!=k) {
        slot.qwen_keys=k;
        slot.qwen_index.reset();
        slot.qwen_bank.reset();
    }
    if (hachi) {
        static const auto cfg=qh::parse_config_from_env();
        if (first < cfg.min_seal_keys) return Status::unsupported;
        if (!slot.qwen_bank.sealed && !qh::seal_layer(slot.qwen_bank,k,c.key_scales,values,c.value_scales,
                a.head_dim,a.kv_heads,first,codec(v.layout),cfg,v.stream)) return Status::unsupported;
        const size_t cells=size_t(rows)*a.heads*a.head_dim;
        const float* query=a.query;
        if (v.layout!=KvLayout::turbo3v) {
            auto* rotated=static_cast<float*>(s.query.get(cells*sizeof(float)));
            ck(cudaMemcpyAsync(rotated,query,cells*sizeof(float),cudaMemcpyDeviceToDevice,cs(v.stream)),"Hachi query copy");
            if (v.layout==KvLayout::saw4k4v) herd::saw4::rotate_query_h128(rotated,a.heads*a.head_dim,rows,v.stream);
            else herd::turbo4::rotate_query(rotated,a.heads*a.head_dim,rows,v.stream);
            query=rotated;
        }
        return qh::decode_layer(slot.qwen_bank,query,k,c.key_scales,values,c.value_scales,a.output,
            a.head_dim,a.heads,a.kv_heads,first,rows,false,a.log_scale,nullptr,end,codec(v.layout),v.stream)
            ? Status::ok : Status::unsupported;
    }
    static const auto cfg=qb::parse_config_from_env();
    const int anchor=(std::max(first,cfg.min_keys)+qb::kQueryAlign-1)/qb::kQueryAlign*qb::kQueryAlign;
    if (anchor>=end-cfg.protected_tail) return Status::unsupported;
    auto& idx=slot.qwen_index;
    idx.ensure_capacity(e->opt_.max_context,a.kv_heads);
    idx.invalidate_from(first);
    idx.reserve_rows(end,v.stream);
    while (idx.indexed_rows<end) {
        const int from=idx.indexed_rows, n=std::min(rows,end-from);
        if (v.layout==KvLayout::saw4k4v) herd::saw4::gather_key(k,c.key_scales,e->kraw_,width,from,n,v.stream,true);
        else if (v.layout==KvLayout::turbo4k3v) herd::turbo4::gather(k,e->kraw_,width,from,n,v.stream);
        else qb::gather_q8_keys(k,c.key_scales,e->kraw_,from,n,a.kv_heads,v.stream);
        qb::update_index_f32(idx,e->kraw_,from,n,a.kv_heads,a.head_dim,v.stream);
    }
    const size_t words=qb::plan_workspace_words(end,a.heads);
    auto* work=static_cast<int*>(s.work.get(words*sizeof(int)));
    const int limit=end-cfg.protected_tail;
    const size_t hq=size_t(a.heads)*a.head_dim;
    const auto run=[&](int from,int to,const qb::DevicePlan* plan) {
        const size_t off=size_t(from-first)*hq;
        herd::turbo3::attend_prefill_turbo3(a.query+off,k,c.key_scales,values,a.output+off,
            a.head_dim,a.heads,a.kv_heads,from,to-from,false,a.log_scale,0,0,false,e->blas_,e->score_,
            size_t(e->chunk_)*a.heads*e->opt_.max_context,nullptr,0,v.stream,v.layout==KvLayout::turbo4k3v,
            c.value_scales,codec(v.layout),nullptr,0,plan);
    };
    int cursor=first;
    bool hit=false;
    for (int cur=anchor;cur<limit;cur+=qb::kQueryAlign) {
        const int to=std::min(cur+qb::kQueryAlign,limit), past=std::max(first,cur-3);
        qb::DevicePlan plan{};
        if (!qb::plan_prefill_rows_f32(idx,cfg,a.query+size_t(past-first)*hq,past,cur,to,
                a.heads,a.kv_heads,a.head_dim,end,work,words,plan,v.stream)) continue;
        if (cursor<cur) run(cursor,cur,nullptr);
        run(cur,to,&plan);
        cursor=to;
        hit=true;
    }
    if (!hit) return Status::unsupported;
    if (cursor<end) run(cursor,end,nullptr);
    return Status::ok;
}
template<bool Hachi>
Status attend(void*,const AttentionV2& a) {
    if (a.visit.is_swa || (a.device_positions && (!Hachi || a.visit.model!=Model::inkling2)))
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
    slot.qwen_bank.reset();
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
Status retire(void* ctx,const VisitV2& v,uint64_t epoch) {
    if (v.model!=Model::inkling2) return reset(ctx,v);
    auto state=states().find(v.engine);
    if (state==states().end() || !state->second.graph_live) return Status::unsupported;
    auto i=state->second.slots.find(slot_key(v));
    if (i==state->second.slots.end() || !i->second.banked) return Status::unsupported;
    return status(i->second.bank->retire_graph(epoch));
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

void preflight() {
    layout_name = std::getenv("HERD_TQ_KV");
    if (!layout_name || !*layout_name) layout_name = "none";
    if (!std::strcmp(layout_name, "none")) layout = KvLayout::native;
    else if (!std::strcmp(layout_name, "turbo3v")) layout = KvLayout::turbo3v;
    else if (!std::strcmp(layout_name, "turbo4k3v")) layout = KvLayout::turbo4k3v;
    else if (!std::strcmp(layout_name, "saw4k4v")) layout = KvLayout::saw4k4v;
    else {
        std::fprintf(stderr, "turboquant-kv: invalid HERD_TQ_KV='%s' (expected none|turbo3v|turbo4k3v|saw4k4v)\n", layout_name);
        std::abort();
    }
    auto& registry = extensions_v2();
    bh::add(registry);
    registry.seal();
    for (unsigned i = 0; i < std::size(providers); ++i) {
        const char* value = std::getenv(extension_names[i]);
        if (!value || !*value || !std::strcmp(value, "0")) continue;
        if (!std::strcmp(value, "1")) providers[i] = registry.find(extension_names[i]);
        if (!providers[i] || layout == KvLayout::native) {
            std::fprintf(stderr, "turboquant-kv: %s=%s requires a registered CUDA V2 provider and compressed HERD_TQ_KV\n",
                         extension_names[i], value);
            std::abort();
        }
        if (std::getenv("HERD_SEAM_TRACE"))
            std::fprintf(stderr,"[herd] registered CUDA V2 provider %s for %s\n",
                         extension_names[i],layout_name);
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
void store(Cache c, const float* k, const float* v, int width, int64_t pos, int n, const long long* at, void* st) {
    if (saw()) {
        herd::saw4::store_key(k, c.k, c.ks, width, pos, n, at, st);
        herd::saw4::store_value(v, c.v, c.vs, width, pos, n, at, st);
    } else {
        if (turbo4()) herd::turbo4::store_key(k, c.k, width, pos, n, at, st);
        else if (at) store_q8_at(k, c.k, c.ks, width, at, n, 0, st);
        else store_q8(k, c.k, c.ks, width, pos, n, st);
        herd::turbo3::store(v, c.v, width, pos, n, at, 0, st);
    }
}

Cache qcache(Qwen35::Block& b) { return {b.k_codes, b.k_scales, b.v_codes, b.v_scales}; }
void qalloc(Qwen35* e) {
    if (extensions_active()) e->opt_.graphs=false;
    if (e->opt_.kv_format != KvFmt::kQ8_0 || e->head_dim_ != 256 || e->n_kv_ <= 0 || e->n_head_ <= 0 ||
        e->n_head_ % e->n_kv_ || e->n_head_ / e->n_kv_ > 8 || e->kv_ring())
        fail("Qwen35 requires --kv q8_0, resident KV, and 256-wide heads");
    const auto p = planes(e->n_kv_ * e->head_dim_);
    float* state = e->state_;
    for (int il = 0; il < int(e->blocks_.size()); ++il) {
        auto& b = e->blocks_[il];
        if (!e->runs(il)) continue;
        if (b.gdn) {
            b.past = state;
            state += size_t(3) * e->conv_dim_;
            b.s = state;
            state += size_t(e->v_heads_) * e->s_dim_ * e->s_dim_;
        } else {
            auto info = visit(e, Model::qwen35, e->bound(), il, 0, il);
            dispatch<&ExtensionV2::preflight>(info);
            b.k_codes = static_cast<int8_t*>(e->kv_alloc(p.key_codes, 1));
            b.k_scales = p.key_scales ? static_cast<uint16_t*>(e->kv_alloc(p.key_scales, 1)) : nullptr;
            b.v_codes = static_cast<int8_t*>(e->kv_alloc(p.value_codes, 1));
            b.v_scales = p.value_scales ? static_cast<uint16_t*>(e->kv_alloc(p.value_scales, 1)) : nullptr;
            dispatch<&ExtensionV2::on_alloc>(info, e->opt_.max_context);
        }
    }
    const auto fewest = size_t(e->mask_ >= 0 ? std::min(e->opt_.window, e->rows_) : 1);
    e->chunk_ = int(std::clamp<size_t>((size_t(16) << 20) / (size_t(e->n_head_) * e->opt_.max_context), fewest, e->rows_));
    if (!e->axes_) {
        const size_t dense = size_t(e->chunk_) * e->n_head_ * e->opt_.max_context;
        const size_t split = size_t(std::max(e->opt_.window, 2)) * e->n_head_ *
            (saw() ? herd::turbo3::saw_record_floats(e->opt_.max_context)
                   : herd::turbo3::split_record_floats(e->opt_.max_context));
        e->score_ = static_cast<float*>(e->dmalloc(std::max(dense,split)*sizeof(float),"compressed attention scores"));
        e->axes_ = static_cast<int32_t*>(e->dmalloc(size_t(e->rows_) * 3 * sizeof(int32_t), "rotary positions"));
        e->h_axes_.resize(size_t(e->rows_) * 3);
    }
}

bool extensions_active() { return providers[0] || providers[1]; }
bool provider_attention(AttentionV2 a, bool prefill, const long long* at, Cache c) {
    if (!extensions_active()) return false;
    std::vector<ImageSpan> images;
    auto* e = static_cast<Engine*>(a.visit.engine);
    for (const auto& im : e->images_)
        images.push_back({{uint64_t(im.at),uint64_t(im.n)},im.rows,uint32_t(im.nx)});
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
void qattend(Qwen35* e, Cache c, int il, int seq, float* q, float* out, int64_t pos, int n,
             bool whole, const long long* at, int room) {
    const float scale = 1.f / std::sqrt(float(e->head_dim_));
    const auto codec = saw() ? KvCodec::kSaw4K4V : KvCodec::kTurbo3V;
    const bool prefill = !at && n >= kStageRows;
    auto info = visit(e, Model::qwen35, seq, il, 0, il);
    info.window=e->mask_>=0 ? e->opt_.window : 0;
    const Range rows{uint64_t(pos), uint64_t(n)};
    if (whole || !provider_attention({info, rows, {0, uint64_t(pos+n)}, q, nullptr, nullptr, nullptr, nullptr,
                              c.k, c.v, out, uint32_t(e->n_head_), uint32_t(e->n_kv_), uint32_t(e->head_dim_), 0, 0, scale}, prefill, at, c)) {
        const auto* v = reinterpret_cast<const uint8_t*>(c.v);
        if (prefill) {
            herd::turbo3::attend_prefill_turbo3(q, c.k, c.ks, v, out, e->head_dim_, e->n_head_, e->n_kv_, pos, n,
                whole, scale, e->mask_ >= 0 ? e->opt_.window : 0, 0, false, e->blas_, e->score_,
                size_t(e->chunk_) * e->n_head_ * e->opt_.max_context, nullptr, 0, e->st_, turbo4(), c.vs, codec);
        } else {
            if (saw()) herd::saw4::rotate_query_h128(q, e->n_head_*e->head_dim_, n, e->st_);
            else if (turbo4()) herd::turbo4::rotate_query(q, e->n_head_*e->head_dim_, n, e->st_);
            herd::turbo3::attend_split_k_decode(q, c.k, c.ks, v, out, e->head_dim_, e->n_head_, e->n_kv_, pos,
                n, whole, scale, e->st_, false, e->score_, 0, std::max<int>(258,e->opt_.max_context), at, room, turbo4(), c.vs, codec);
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
void qattn(Qwen35* e, Qwen35::Block& b, int il, int64_t pos, int n) { qrun(e,b,il,pos,n,false); }
void qblock(Qwen35* e, Qwen35::Block& b, int il, int64_t pos, int n) { qrun(e,b,il,pos,n,true); }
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
}
void qprefetch(Qwen35*, int, int) {} // Resident compressed planes require no native staging.

// Qwen4 uses the same dense-attention math as Qwen35.  Keep its native Q8
// allocations (the compressed rows fit inside them), leave QSA/indexer layers
// on the original path, and compress only dense full-attention layers.
using Q4Store = void (*)(Qwen4*, Qwen4::Block&, int64_t, int, bool);
using Q4Attn = void (*)(Qwen4*, Qwen4::Block&, int, int64_t, int);
using Q4Rows = void (*)(Qwen4*, Qwen4::Block&, int, int);
Q4Store original_q4store;
Q4Attn original_q4attn;
Q4Rows original_q4rows;
void (*original_lfattn)(Lfm2Moe*, Lfm2Moe::Block&, int64_t, int) = nullptr;
void (*original_lmrows)(Lfm2Moe*, Lfm2Moe::Block&, int) = nullptr;

Cache q4cache(Qwen4::Block& b) { return {b.k_codes, b.k_scales, b.v_codes, b.v_scales}; }

void q4attend_values(const float* q, Cache c, int64_t pos, int n, const long long* at, int room,
                     float* out, int dim, int heads, int kv_heads, float scale, void* stream) {
    const auto codec = saw() ? KvCodec::kSaw4K4V : KvCodec::kTurbo3V;
    if (!at && n >= kStageRows) {
        // LFM2/Qwen4 share the prefill entry; caller supplies its score arena
        // through q4attend's normal path. This helper handles row/decode only.
        std::abort();
    }
    if (saw()) herd::saw4::rotate_query_h128(const_cast<float*>(q), heads * dim, n, stream);
    else if (turbo4()) herd::turbo4::rotate_query(const_cast<float*>(q), heads * dim, n, stream);
    herd::turbo3::attend_split_k_decode(const_cast<float*>(q), c.k, c.ks, reinterpret_cast<const uint8_t*>(c.v), out,
        dim, heads, kv_heads, pos, n, false, scale, stream, false, nullptr, 0, 0, at, room, turbo4(), c.vs, codec);
}

void q4store(Qwen4* e, Qwen4::Block& b, int64_t pos, int n, bool kv_proj_done) {
    if (b.idx_block > 0 || e->kv_ring() > 0 || e->basinkv_on() || e->opt_.kv_format != KvFmt::kQ8_0) {
        original_q4store(e, b, pos, n, kv_proj_done);
        return;
    }
    int64_t first;
    const int32_t* axes = e->turns(pos, n, &first);
    const long long* at = e->recording_ ? e->at_ : nullptr;
    if (!kv_proj_done) e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, n, e->xq_);
    head_norm_rope(e->kraw_, e->head_dim_, fp(b.k_norm), e->k_, e->head_dim_, e->n_kv_, e->n_rot_,
                   e->theta_scale_, first, n, e->rms_eps_, e->st_, nullptr, axes, e->sections_,
                   at ? at + 1 : nullptr);
    store(q4cache(b), e->k_, e->v_, e->n_kv_ * e->head_dim_, pos, n, at, e->st_);
}

void q4attend(Qwen4* e, Cache c, int64_t pos, int n, bool whole, const long long* at, int room) {
    const float scale = e->attn_scale_;
    const auto codec = saw() ? KvCodec::kSaw4K4V : KvCodec::kTurbo3V;
    const bool prefill = !at && n >= kStageRows;
    if (prefill) {
        herd::turbo3::attend_prefill_turbo3(e->q_, c.k, c.ks, reinterpret_cast<const uint8_t*>(c.v), e->att_,
            e->head_dim_, e->n_head_, e->n_kv_, pos, n, whole, scale, 0,
            0, false, e->blas_, e->score_, size_t(e->chunk_) * e->n_head_ * e->opt_.max_context,
            nullptr, 0, e->st_, turbo4(), c.vs, codec);
    } else {
        if (saw()) herd::saw4::rotate_query_h128(e->q_, e->n_head_ * e->head_dim_, n, e->st_);
        else if (turbo4()) herd::turbo4::rotate_query(e->q_, e->n_head_ * e->head_dim_, n, e->st_);
        herd::turbo3::attend_split_k_decode(e->q_, c.k, c.ks, reinterpret_cast<const uint8_t*>(c.v), e->att_,
            e->head_dim_, e->n_head_, e->n_kv_, pos, n, whole, scale, e->st_, false, e->score_, 0,
            std::max<int>(258, e->opt_.max_context), at, room, turbo4(), c.vs, codec);
    }
}

void q4rows(Qwen4* e, Qwen4::Block& b, int il, int n);

void q4attn(Qwen4* e, Qwen4::Block& b, int il, int64_t pos, int n) {
    if (e->rows_of_) return q4rows(e, b, il, n);
    if (b.idx_block > 0 || e->kv_ring() > 0 || e->basinkv_on() || e->opt_.kv_format != KvFmt::kQ8_0)
        return original_q4attn(e, b, il, pos, n);
    int64_t first;
    const int32_t* axes = e->turns(pos, n, &first);
    const long long* at = e->recording_ ? e->at_ : nullptr;
    e->lin(b.wq, e->xn_, e->qg_, n, e->xq_);
    head_norm_rope(e->qg_, 2 * e->head_dim_, fp(b.q_norm), e->q_, e->head_dim_, e->n_head_, e->n_rot_,
                   e->theta_scale_, first, n, e->rms_eps_, e->st_, nullptr, axes, e->sections_,
                   at ? at + 1 : nullptr);
    q4store(e, b, pos, n, false);
    q4attend(e, q4cache(b), pos, n, false, at, at ? e->room(n) : 0);
    mul_sigmoid(e->att_, e->qg_ + e->head_dim_, e->head_dim_, n * e->n_head_, 2 * e->head_dim_, false, e->st_);
    e->lin(b.wo, e->att_, e->ao_, n);
}

void q4rows(Qwen4* e, Qwen4::Block& b, int il, int n) {
    if (b.idx_block > 0 || e->kv_ring() > 0 || e->basinkv_on() || e->opt_.kv_format != KvFmt::kQ8_0)
        return original_q4rows(e, b, il, n);
    const int width = e->n_kv_ * e->head_dim_;
    e->lin(b.wq, e->xn_, e->qg_, n, e->xq_);
    e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, n, e->xq_);
    head_norm_rope_rows(e->qg_, 2 * e->head_dim_, fp(b.q_norm), e->q_, e->head_dim_, e->n_head_, e->n_rot_,
                        e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, e->at_ + 1);
    head_norm_rope_rows(e->kraw_, e->head_dim_, fp(b.k_norm), e->k_, e->head_dim_, e->n_kv_, e->n_rot_,
                        e->theta_scale_, n, e->rms_eps_, e->st_, e->sections_, e->at_ + 1);
    for (int i = 0; i < n;) {
        const auto& r = e->rows_of_[i];
        int m = i + 1 < n && e->rows_of_[i + 1].seq == r.seq ? 2 : 1;
        auto buf = [&](auto* p) { return p ? static_cast<decltype(p)>(e->seq_buf(r.seq, p)) : nullptr; };
        Cache c{buf(b.k_codes), buf(b.k_scales), buf(b.v_codes), buf(b.v_scales)};
        const auto* at = e->at_ + 2 * i;
        store(c, e->k_ + size_t(i) * width, e->v_ + size_t(i) * width, width, r.pos, m, at, e->st_);
        const auto old = std::exchange(e->pos_, r.pos);
        const int room = e->room(m);
        e->pos_ = old;
        q4attend(e, c, r.pos, m, false, at, room);
        i += m;
    }
    mul_sigmoid(e->att_, e->qg_ + e->head_dim_, e->head_dim_, n * e->n_head_, 2 * e->head_dim_, false, e->st_);
    e->lin(b.wo, e->att_, e->ao_, n);
}

void lfattn(Lfm2Moe* e, Lfm2Moe::Block& b, int64_t pos, int n);

void lmrows(Lfm2Moe* e, Lfm2Moe::Block& b, int n) {
    // Turbo kernels require 128-wide heads and Q8 resident rows. Any other
    // geometry (e.g. head_dim 64) keeps its native Q8 allocation untouched
    // via no-op fail-closed to the original path: no partial compression.
    if (!e->q8() || e->head_dim_ != 128) return original_lmrows(e, b, n);
    const int width = e->n_kv_ * e->head_dim_, hq = e->n_head_ * e->head_dim_;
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
        q4attend_values(e->q_ + size_t(i) * hq, c, r.pos, 1, at, room, e->att_ + size_t(i) * hq,
                        e->head_dim_, e->n_head_, e->n_kv_, 1.f / std::sqrt(float(e->head_dim_)), e->st_);
    }
    e->lin(b.wo, e->att_, e->ao_, n);
}

void lfattn(Lfm2Moe* e, Lfm2Moe::Block& b, int64_t pos, int n) {
    if (e->rows_of_) return lmrows(e, b, n);
    // Same fail-closed gate as lmrows: non-128 heads or non-Q8 stay native.
    if (!e->q8() || e->head_dim_ != 128) return original_lfattn(e, b, pos, n);
    const long long* at = e->recording_ ? e->at_ : nullptr;
    e->lin(b.wq, e->xn_, e->qraw_, n, e->xq_);
    head_norm_rope(e->qraw_, e->head_dim_, fp(b.q_norm), e->q_, e->head_dim_, e->n_head_, e->n_rot_,
                   e->theta_scale_, pos, n, e->rms_eps_, e->st_, nullptr, nullptr, 1, at ? at + 1 : nullptr);
    e->lin(b.wk, e->xn_, e->kraw_, n, e->xq_);
    head_norm_rope(e->kraw_, e->head_dim_, fp(b.k_norm), e->k_, e->head_dim_, e->n_kv_, e->n_rot_,
                   e->theta_scale_, pos, n, e->rms_eps_, e->st_, nullptr, nullptr, 1, at ? at + 1 : nullptr);
    e->lin(b.wv, e->xn_, e->v_, n, e->xq_);
    Cache c{b.k_codes, b.k_scales, b.v_codes, b.v_scales};
    store(c, e->k_, e->v_, e->n_kv_ * e->head_dim_, pos, n, at, e->st_);
    const auto codec = saw() ? KvCodec::kSaw4K4V : KvCodec::kTurbo3V;
    if (!at && n >= kStageRows) {
        herd::turbo3::attend_prefill_turbo3(e->q_, c.k, c.ks, reinterpret_cast<const uint8_t*>(c.v), e->att_,
            e->head_dim_, e->n_head_, e->n_kv_, pos, n, false, 1.f / std::sqrt(float(e->head_dim_)), 0,
            0, false, e->blas_, e->score_, size_t(e->chunk_) * e->n_head_ * e->opt_.max_context,
            nullptr, 0, e->st_, turbo4(), c.vs, codec);
    } else {
        q4attend_values(e->q_, c, pos, n, at, at ? e->room(n) : 0, e->att_, e->head_dim_, e->n_head_, e->n_kv_,
                        1.f / std::sqrt(float(e->head_dim_)), e->st_);
    }
    e->lin(b.wo, e->att_, e->ao_, n);
}

// Inkling holds one pointer per K/V plane. Each allocation is still owned and
// rebound by Engine, with row-interleaved Q8/SAW scales where required.
void ialloc(Inkling2* e) {
    if (e->head_dim_ != 128 || e->n_kv_ <= 0 || e->n_head_ <= 0 || e->n_head_%e->n_kv_ ||
        e->n_rel_ <= 0 || e->n_rel_ > 128 || e->opt_.kv_resident)
        fail("Inkling2 requires resident KV and 128-wide heads");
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
                if (!providers[1] || !e->opt_.kv_grow || e->opt_.batch!=0 || e->again_!=SIZE_MAX || !e->vmm_)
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
        herd::saw4::store_key(k,scratch,ks,width,0,n,nullptr,st);
        herd::saw4::store_value(v,vc,vs,width,0,n,nullptr,st);
        herd::ink_kv::scatter_saw(scratch,ks,vc,vs,ek,ev,width,pos,n,at,st);
    } else {
        if (turbo4()) herd::turbo4::store_key(k,ek,width,pos,n,at,st);
        else herd::turbo3::store_key(k,ek,width,pos,n,at,0,st);
        herd::turbo3::store(v,ev,width,pos,n,at,0,st);
    }
}
void iqkv(const InkQkv& a, void* st) {
    if (!full_ink()) return original_iqkv(a,st);
    auto b = a;
    std::tie(b.keys,b.vals) = ink_stage(1);
    b.ring = 1; b.kvq8 = b.kv8 = false;
    original_iqkv(b,st);
    istore(a.keys,a.vals,a.k,a.v,a.pos,1,a.at,st);
}
void iqkv_win(const InkQkv& a,int n,float* ks,float* vs,size_t stride,unsigned bits,void* st) {
    if (!full_ink()) return original_iqkv_win(a,n,ks,vs,stride,bits,st);
    auto b = a;
    std::tie(b.keys,b.vals) = ink_stage(n);
    b.ring = n; b.kvq8 = b.kv8 = false;
    original_iqkv_win(b,n,ks,vs,stride,bits,st);
    istore(a.keys,a.vals,a.k,a.v,a.pos,n,a.at,st);
}
void iqkv_rows(const InkQkv& a,const InkQkvRows& r,int n,void* st) {
    if (!full_ink()) return original_iqkv_rows(a,r,n,st);
    auto b = a;
    auto dst = r;
    auto [k,v] = ink_stage(n);
    const int width = a.n_kv*a.dim;
    b.ring = 1; b.kvq8 = b.kv8 = false;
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
    if (std::getenv("HERD_SEAM_TRACE") && hits[prefill]++ < 4)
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
            if (b.gdn || !e->runs(i)) continue;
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
    return std::is_same_v<E,Inkling2> ? 0x494b0200u : 0x51570200u;
}
template<class Fn> void engine_visits(Engine* e, int seq, Fn&& fn);
void retire_ink(Engine* e,bh::State& state);
template<class E> void save_rows(E* e,int64_t first,int64_t n,uint8_t* dst) {
    herd::turbo_kv::Rows slice;
    if (!herd::turbo_kv::row_slice(e->opt_.max_context,first,n,first,n,4,slice)) fail("save rows outside context");
    if (!n) return;
    const uint32_t tag=model_marker<E>()|uint32_t(layout);
    for (int64_t i=0;i<n;++i) std::memcpy(dst+i*4,&tag,4);
    if constexpr (std::is_same_v<E,Inkling2>) {
        if (auto i=bh::states().find(e); i!=bh::states().end()) {
            if (i->second.graph_live) retire_ink(e,i->second);
            i->second.restore(e->st_);
        }
    }
    ck(cudaStreamSynchronize(cs(e->st_)),"compressed save rows");
    auto* archive = dst;
    dst+=n*4;
    each_plane(e,[&](auto* ptr,size_t width){
        if (!width) return;
        ck(cudaMemcpy(dst,reinterpret_cast<const uint8_t*>(ptr)+size_t(first)*width,size_t(n)*width,cudaMemcpyDeviceToHost),"compressed save rows");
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
    }
}
void retire_ink(Engine* e,bh::State& state) {
    // drop_recordings preserves graphs stamped with the current call.
    ++e->rec_call_;
    e->drop_recordings();
    e->trim_step_graphs(0,true);
    ck(cudaStreamSynchronize(cs(e->st_)),"Inkling2 graph retirement");
    engine_visits(e,e->bound(),[&](const VisitV2& info) {
        dispatch<&ExtensionV2::on_graph_epoch_retire>(info,state.graph_epoch);
    });
    ++state.graph_epoch;
    state.graph_live=false;
}
using Run=void (*)(Engine*,const int32_t*,int);
Run original_run;
void run(Engine* e,const int32_t* tokens,int n) {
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
    if (boundary) {
        const bool graphs=e->opt_.graphs;
        struct Restore { Engine* e; bool graphs; ~Restore() { e->opt_.graphs=graphs; } } restore{e,graphs};
        e->opt_.graphs=false;
        original_run(e,tokens,n);
        state.image_generation=e->images_set_;
        state.bank_frontier=end>=bh::minimum_seal && n==1 && !e->windowed_ && !e->win_ ? end : 0;
        if (state.bank_frontier && graphs && !state.planes.empty()) {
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
                if (freed && std::getenv("HERD_SEAM_TRACE"))
                    std::fprintf(stderr,"[herd] Inkling2 VMM cold KV released %zu bytes\n",freed);
            }
        }
        return;
    }
    if (e->opt_.graphs && !state.graph_live) {
        engine_visits(e,e->bound(),[&](const VisitV2& info) {
            auto i=state.slots.find(bh::slot_key(info));
            if (i!=state.slots.end() && i->second.banked &&
                i->second.bank->acquire_graph(state.graph_epoch)!=bh::bi::Result::ok) fail("Inkling2 graph lease");
        });
        state.graph_live=true;
    }
    original_run(e,tokens,n);
}
using Cover=void (*)(Engine*,int64_t);
Cover original_cover;
void cover(Engine* e,int64_t end) {
    original_cover(e,end);
    auto i=bh::states().find(e);
    if (i==bh::states().end() || i->second.planes.empty()) return;
    auto& state=i->second;
    // Calls other than the wrapped run may read exact compressed rows.
    if (!state.running) {
        if (state.graph_live && std::any_of(state.planes.begin(),state.planes.end(),[](const auto& entry) {
            return !entry.second.backing.empty();
        })) retire_ink(e,state);
        state.restore(e->st_);
    }
    for (auto& [_,p]:state.planes) {
        const size_t first=p.backing.size()/p.plane.row_bytes();
        const auto target=std::min<int64_t>(p.plane.max_rows(),std::max(end,e->kv_rows_for(end)));
        if (size_t(end)>first && !p.plane.is_range_mapped(first,end) &&
            !p.plane.ensure_mapped(first,target,e->st_)) fail("map Inkling2 KV tail");
    }
}
using Keep=void (*)(Engine*,int);
using Reset=void (*)(Engine*);
Reset original_destroy;
void destroy(Engine* e) {
    if (extensions_active()) {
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
                for (auto& [_,slot]:i->second.slots) if (slot.banked &&
                    slot.bank->retire_graph(i->second.graph_epoch)!=bh::bi::Result::ok) fail("Inkling2 graph destruction");
            }
            table.erase(i);
            if (device!=e->device_) ck(cudaSetDevice(device),"CUDA attention restore device");
        }
    }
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
    if (n<offered) ck(cudaStreamSynchronize(cs(e->st_)),"compressed KV rollback");
    engine_visits(e,e->bound(),[&](const VisitV2& info) {
        if (n<offered) dispatch<&ExtensionV2::on_rollback>(info,Range{uint64_t(first+n),uint64_t(offered-n)});
        dispatch<&ExtensionV2::on_commit>(info,Range{uint64_t(first),uint64_t(n)});
    });
}
void reset(Engine* e) {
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
            i->second.slots.clear();
        }
    }
    e->drop_recordings();
    e->trim_step_graphs(0,true);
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

int register_seams() {
    if (layout == KvLayout::native) return 0;
    struct Seam { const char* symbol; void* replacement; void** original; };
    static void* unused[22]{};
#define HOOK(symbol, replacement, original) {symbol,herd::raw(replacement),reinterpret_cast<void**>(&original)}
    const Seam seams[]{
        HOOK("_ZN6strata4poly6Qwen3512alloc_cachesEv",&qalloc,unused[0]),
        HOOK("_ZN6strata4poly6Qwen3510attn_storeERNS1_5BlockEli",&qstore,unused[1]),
        HOOK("_ZN6strata4poly6Qwen354attnERNS1_5BlockEili",&qattn,unused[2]),
        HOOK("_ZN6strata4poly6Qwen3515attn_block_passERNS1_5BlockEili",&qblock,unused[3]),
        HOOK("_ZN6strata4poly6Qwen359attn_rowsERNS1_5BlockEii",&qrows,unused[4]),
        HOOK("_ZNK6strata4poly6Qwen3514card_row_bytesEv",&row_bytes<Qwen35>,unused[5]),
        HOOK("_ZN6strata4poly6Qwen3514save_card_rowsEllPh",&save_rows<Qwen35>,unused[6]),
        HOOK("_ZN6strata4poly6Qwen3514load_card_rowsEPKhllll",&load_rows<Qwen35>,unused[7]),
        HOOK("_ZN6strata4poly6Qwen3514prefetch_layerEii",&qprefetch,unused[8]),
        HOOK("_ZN6strata4poly5Qwen410attn_storeERNS1_5BlockElib",&q4store,original_q4store),
        HOOK("_ZN6strata4poly5Qwen44attnERNS1_5BlockEili",&q4attn,original_q4attn),
        HOOK("_ZN6strata4poly5Qwen49attn_rowsERNS1_5BlockEii",&q4rows,original_q4rows),
        HOOK("_ZN6strata4poly7Lfm2Moe4attnERNS1_5BlockEli",&lfattn,original_lfattn),
        HOOK("_ZN6strata4poly7Lfm2Moe9attn_rowsERNS1_5BlockEi",&lmrows,original_lmrows),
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
        HOOK("_ZN6strata4poly6Engine3runEPKii",&run,original_run),
        HOOK("_ZN6strata4poly6Engine4keepEi",&keep,original_keep),
        HOOK("_ZN6strata4poly6Engine5resetEv",&reset,original_reset),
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
    return std::size(seams);
}
} // namespace
HERD_MODULE(turboquant_kv,"turboquant-kv","Compressed Qwen35, Qwen4, LFM2 and Inkling2 KV on CUDA",nullptr,false,
            preflight,register_seams,nullptr)
