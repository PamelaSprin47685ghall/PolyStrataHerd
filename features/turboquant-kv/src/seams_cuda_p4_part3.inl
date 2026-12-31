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

#include "seams_cuda_musa_tail.inl"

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
