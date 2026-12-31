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

#include "seams_cuda_bh_ext.inl"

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

#include "seams_cuda_musa_part1.inl"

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

