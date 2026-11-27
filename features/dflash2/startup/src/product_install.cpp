// Experimental single-sequence DFlash2 adapter. Requires no-graph Qwen35.
#include <dflash2/engine_capture.hpp>
#include <dflash2/ports_assembly.hpp>
#include <dflash2/source_plan.hpp>
#include <dflash2/ring_drain.hpp>
#include <dflash2/drained_adopt.hpp>
#include <dflash2/lookup_mapping.hpp>
#include <dflash2/draft_session.hpp>
#include <herd/module.hpp>
#include <herd/patch.hpp>
#include <qwen35.hpp>
#include <hip/hip_runtime.h>
#define private public
#include <strata/spec/suffix_drafter.hpp>
#undef private
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

using namespace strata::poly;
using namespace herd::dflash2;
namespace {
using Eval = void(*)(Engine*, const int32_t*, int, bool);
using Window = void(*)(Engine*, const int32_t*, int);
using Keep = void(*)(Engine*, int);
using Read = bool(*)(Engine*,const int32_t*,int,const Engine::Mark*,int,const std::function<bool(int,int)>*,const Engine::CoRead*,int);
using Reset = void(*)(strata::spec::SuffixDrafter*);
using Propose = int(*)(strata::spec::SuffixDrafter*,int,int32_t*);
Eval orig_eval = nullptr;
Window orig_window = nullptr;
Keep orig_keep = nullptr;
Read orig_read = nullptr;
Reset orig_reset = nullptr;
Propose orig_propose = nullptr;
constexpr int capacity = 2048;
struct Runtime {
    using Clock = std::chrono::steady_clock;
    double arm_ms = 0, disarm_ms = 0, draft_ms = 0, commit_ms = 0;
    unsigned long rounds = 0;
    Engine* engine = nullptr;
    float* storage = nullptr;
    TapTag* tags = nullptr;
    uint32_t* status = nullptr;
    std::shared_ptr<PortsAssembly> assembly;
    std::unique_ptr<DraftSource> source;
    uint64_t epoch = 0;
    int64_t first = 0;
    int count = 0;
    bool pending = false;
    bool broken = false;
    bool proposing = false;
    int proposed = 0;
    int64_t proposal_pos = -1;
    std::vector<int32_t> proposal;
    std::vector<float> rows;
    std::vector<TapTag> host_tags;
    ~Runtime() { std::fprintf(stderr, "[dflash2] time arm=%.3fms disarm=%.3fms draft=%.3fms commit=%.3fms rounds=%lu\n", arm_ms, disarm_ms, draft_ms, commit_ms, rounds); source.reset(); assembly.reset(); if (storage) hipFree(storage); if (tags) hipFree(tags); if (status) hipFree(status); }
};
thread_local std::unique_ptr<Runtime> runtime;
thread_local bool inside_read = false;
thread_local bool saw_read_eval = false;
thread_local bool nested = false;
bool enabled() { const char* p = std::getenv("HERD_DFLASH2_CHECKPOINT"); return p && *p; }
void disable(Runtime& s, const char* why) { if (!s.broken) std::fprintf(stderr,"[dflash2] disabled: %s\n",why); s.broken = true; s.pending = false; s.proposal.clear(); }
Runtime* bind(Engine* e) {
    if (!enabled()) return nullptr;
    if (runtime && runtime->engine != e) { disable(*runtime,"multiple engines unsupported"); return nullptr; }
    if (runtime) return runtime.get();
    auto s = std::make_unique<Runtime>();
    s->engine = e;
    if (e->opt_.batch != 0 || e->opt_.graphs || e->split_) { std::fprintf(stderr,"[dflash2] disabled: requires --batch 0 --no-graphs and one device\n"); return nullptr; }
    if (hipMalloc(&s->storage, size_t(capacity) * kTapRowFloats * sizeof(float)) != hipSuccess ||
        hipMalloc(&s->tags, size_t(capacity) * kTapLayers * sizeof(TapTag)) != hipSuccess ||
        hipMalloc(&s->status, sizeof(uint32_t)) != hipSuccess) { std::fprintf(stderr,"[dflash2] disabled: capture allocation failed\n"); return nullptr; }
    try {
        s->assembly = make_ports_assembly(*e);
        SourcePlan plan; plan.checkpoint = std::getenv("HERD_DFLASH2_CHECKPOINT");
        s->source = build_owned_source(plan, s->assembly);
    } catch (const std::exception& ex) { std::fprintf(stderr,"[dflash2] disabled: %s\n", ex.what()); return nullptr; }
    runtime = std::move(s);
    return runtime.get();
}
bool capture_begin(Runtime& s, int n, bool windowed) {
    if (s.broken || s.pending || n < 1 || n > capacity) return false;
    s.first = s.engine->pos(); s.count = n;
    std::string why;
    const auto start = Runtime::Clock::now();
    const bool ok = arm_rows(*s.engine,{n,windowed,++s.epoch},s.storage,s.tags,capacity,s.status,&why);
    s.arm_ms += std::chrono::duration<double, std::milli>(Runtime::Clock::now() - start).count();
    if (!ok) { disable(s,why.c_str()); return false; }
    return true;
}
bool capture_end(Runtime& s) {
    std::string why;
    const auto start = Runtime::Clock::now();
    const bool ok = disarm_rows(s.status,&why);
    s.disarm_ms += std::chrono::duration<double, std::milli>(Runtime::Clock::now() - start).count();
    if (!ok) { disable(s,why.c_str()); return false; }
    return true;
}
void commit(Runtime& s, int n) {
    if (s.broken || n < 1 || n > s.count) { disable(s,"invalid committed row count"); return; }
    const auto start = Runtime::Clock::now();
    struct CommitTimer {
        Runtime& state;
        Runtime::Clock::time_point start;
        ~CommitTimer() { state.commit_ms += std::chrono::duration<double, std::milli>(Runtime::Clock::now() - start).count(); }
    } timer{s, start};
    try {
        s.rows.resize(size_t(n)*kTapRowFloats); s.host_tags.resize(size_t(n)*kTapLayers);
        const auto plan = plan_drain(s.first,s.first+n,capacity);
        std::string why;
        if (!drain_ring({s.storage,s.tags,capacity,s.epoch},plan,kAllTapLayers,s.rows.data(),s.host_tags.data(),s.engine->st_,&why)) { disable(s,why.c_str()); return; }
        auto& store = s.assembly->rows();
        if (!store.empty() && store.newest()+1 != s.first) store.truncate_from(0);
        if (!adopt_drained(store,s.rows.data(),s.host_tags.data(),n,s.epoch,1,&why,true)) disable(s,why.c_str());
    } catch (const std::exception& ex) { disable(s,ex.what()); }
}
void eval(Engine* e,const int32_t* t,int n,bool logits) {
    if (nested) { orig_eval(e,t,n,logits); return; }
    if (inside_read) saw_read_eval = true;
    Runtime* s = bind(e);
    bool armed = s && capture_begin(*s,n,false);
    nested = true;
    try { orig_eval(e,t,n,logits); } catch (...) { nested = false; if (armed) { std::string why; disarm_rows(s->status,&why); disable(*s,"target eval failed"); } throw; }
    nested = false;
    if (armed && capture_end(*s)) commit(*s,n);
}
void window(Engine* e,const int32_t* t,int n) {
    Runtime* s = bind(e);
    bool armed = s && capture_begin(*s,n,true);
    bool chosen = s && s->proposal_pos == e->pos() && n > 1 && size_t(n-1) <= s->proposal.size() && std::equal(t+1,t+n,s->proposal.begin());
    if (s) { s->proposing = chosen; s->proposed = chosen ? n-1 : 0; }
    nested = true;
    try { orig_window(e,t,n); } catch (...) { nested = false; if (armed) { std::string why; disarm_rows(s->status,&why); disable(*s,"target window failed"); } throw; }
    nested = false;
    if (armed && capture_end(*s)) s->pending = true;
}
void keep(Engine* e,int n) {
    Runtime* s = runtime && runtime->engine == e ? runtime.get() : nullptr;
    orig_keep(e,n);
    if (!s) return;
    if (s->proposing) std::fprintf(stderr,"[dflash2] pos=%lld proposed=%d accepted=%d\n",(long long)s->proposal_pos,s->proposed,std::max(0,n-1));
    s->proposing = false; s->proposal.clear(); s->proposal_pos = -1;
    if (s->pending) { s->pending = false; commit(*s,n); }
}
bool read(Engine* e,const int32_t* t,int n,const Engine::Mark* m,int nm,const std::function<bool(int,int)>* f,const Engine::CoRead* c,int nc) {
    bool old = inside_read, old_saw = saw_read_eval; inside_read = true; saw_read_eval = false;
    bool ok;
    try { ok = orig_read(e,t,n,m,nm,f,c,nc); } catch (...) { inside_read=old; saw_read_eval=old_saw; throw; }
    bool captured = saw_read_eval; inside_read=old; saw_read_eval=old_saw;
    if (runtime && runtime->engine == e && n > 0 && !captured) disable(*runtime,"long prefill uses unsupported layer-major read");
    return ok;
}
void reset(strata::spec::SuffixDrafter* self) {
    if (runtime) { runtime->proposal.clear(); runtime->proposal_pos=-1; }
    orig_reset(self);
}
int propose(strata::spec::SuffixDrafter* self,int max_k,int32_t* out) {
    Runtime* s = runtime.get();
    if (!s || s->broken || !self || !out || max_k <= 0) return orig_propose(self,max_k,out);
    const auto& h = self->history();
    const int64_t pos = s->engine->pos();
    if (h.empty() || int64_t(h.size()) != pos+1) return orig_propose(self,max_k,out);
    try {
        const char* draft = std::getenv("HERD_DFLASH2_DRAFT");
        if (draft && std::strcmp(draft, "0") == 0) return orig_propose(self,max_k,out);
        const auto start = Runtime::Clock::now();
        auto p = s->source->propose(h.back(),pos,std::min(max_k,7));
        s->draft_ms += std::chrono::duration<double, std::milli>(Runtime::Clock::now() - start).count();
        ++s->rounds;
        int placed = place_rows(p,max_k,out);
        if (!placed) return orig_propose(self,max_k,out);
        self->last_match_ = match_for_rows(placed);
        s->proposal = std::move(p); s->proposal_pos = pos;
        return placed;
    } catch (const std::exception& ex) { disable(*s,ex.what()); return orig_propose(self,max_k,out); }
}
int register_seams() {
    struct Entry { const char* name; const char* symbol; void* replacement; void** original; };
    Entry entries[] = {
      {"dflash2.eval","_ZN6strata4poly6Engine4evalEPKiib",herd::raw(&eval),reinterpret_cast<void**>(&orig_eval)},
      {"dflash2.read","_ZN6strata4poly6Engine4readEPKiiPKNS1_4MarkEiPKSt8functionIFbiiEEPKNS1_6CoReadEi",herd::raw(&read),reinterpret_cast<void**>(&orig_read)},
      {"dflash2.window","_ZN6strata4poly6Engine6windowEPKii",herd::raw(&window),reinterpret_cast<void**>(&orig_window)},
      {"dflash2.keep","_ZN6strata4poly6Engine4keepEi",herd::raw(&keep),reinterpret_cast<void**>(&orig_keep)},
      {"dflash2.tail","_ZN6strata4poly6Qwen3510layer_tailERNS0_5LayerEii",tail_replacement(),original_slot()},
      {"dflash2.propose","_ZN6strata4spec13SuffixDrafter7proposeEiPi",herd::raw(&propose),reinterpret_cast<void**>(&orig_propose)},
      {"dflash2.reset","_ZN6strata4spec13SuffixDrafter5resetEv",herd::raw(&reset),reinterpret_cast<void**>(&orig_reset)}
    };
    for (const auto& x : entries) { void* target=herd::resolve(x.symbol); if (!target) { std::fprintf(stderr,"[dflash2] missing %s\n",x.symbol); std::abort(); } (void)herd::add_for("dflash2",x.name,target,x.replacement,x.original,nullptr); }
    return int(sizeof(entries)/sizeof(entries[0]));
}
}
HERD_MODULE(dflash2,"dflash2","Experimental DFlash2",nullptr,true,nullptr,register_seams,nullptr)
