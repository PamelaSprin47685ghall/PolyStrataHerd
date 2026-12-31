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
