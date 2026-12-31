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
