namespace {
enum class SealPhase { Register, Select, Project };
constexpr size_t kSealArenaCells = size_t(1) << 20;

struct SealPlan {
    SealSource source{};
    const float* query = nullptr;
    int obs_n = 0, obs_start = 0;
    size_t score_cells = 0;
    int rot = 0, rk = 0, rv = 0, mid = 0, parts = 0;
    bool auto_route = false, energy = false, gram_queued = false, eb_queued = false;
    float* readback = nullptr;
    float* device_scores = nullptr;
    float* factors = nullptr;
    unsigned lane = 0;
    int kept = 0;
    float mass[2]{};
    bool mass_valid[2]{};
    int scb_head = -1, eb_head = -1;
    size_t bytes = 0;
    vmm::SealBudget budget{};
};

// One transient arena for all analyses. Only the solved factors and pinned
// readbacks must survive a layer boundary; Gram/EB tiles are stream-ordered.
struct SealWork {
    static constexpr unsigned kLanes = SealProjectionStreams::lanes;
    SealProjectionStreams local_projection;
    SealProjectionStreams& projection;
    std::array<hipStream_t, kLanes> streams{};
    float* device = nullptr;
    float* scratch;
    size_t scratch_floats;
    float* host = nullptr;
    unsigned pending = 0;
    size_t layers, next = 0, host_stride = 0, device_stride = 0;
    unsigned lanes, batch, analysis_heads;
    std::vector<int32_t> selection[2];
    std::vector<float> pooled;

    SealWork(hipStream_t stream, size_t layers, float* buffer, size_t cells, unsigned analysis_heads,
             SealProjectionStreams* reusable)
        : projection(reusable ? *reusable : local_projection), scratch(buffer), scratch_floats(cells),
          layers(layers), lanes(std::min<size_t>(layers, kLanes)),
        // Fit all head jobs, retained factor panels and score readbacks in
        // the existing arena; keep the ten-layer dispatch when it fits.
        batch(std::min<size_t>(layers, kSealBatch)), analysis_heads(analysis_heads) {
        streams[0] = stream;
    }

    void start_lanes() {
        // Analysis and readback use the caller stream. Auxiliary lanes start
        // reading factors only after the diagnostics wait has completed.
        projection.reserve(lanes);
        for (unsigned i = 1; i < lanes; ++i) streams[i] = reinterpret_cast<hipStream_t>(projection.stream(i));
    }

    void assign(SealPlan& plan, size_t readback_cells, size_t factor_stride) {
        if (!host) {
            host_stride = readback_cells;
            device_stride = factor_stride;
            hip_require(hipHostMalloc(&host, layers * host_stride * sizeof(float), hipHostMallocDefault),
                        "malloc seal readback");
            const size_t stride = analysis_heads * kSealArenaCells + host_stride;
            const size_t factors = layers * device_stride;
            if (scratch && scratch_floats >= factors + stride)
                batch = std::min<size_t>(batch, (scratch_floats - factors) / stride);
            else if (analysis_heads == 2)
                batch = std::min(batch, 7u);
            const size_t cells = batch * stride + factors;
            if (scratch && cells <= scratch_floats) device = scratch;
            else hip_require(hipMalloc(&device, cells * sizeof(float)), "malloc seal workspace");
            start_lanes();
        }
        plan.lane = next % lanes;
        plan.readback = host + next * host_stride;
        plan.device_scores = device + batch * analysis_heads * kSealArenaCells + (next % batch) * host_stride;
        plan.factors = device + batch * (analysis_heads * kSealArenaCells + host_stride) + next * device_stride;
        ++next;
    }
    void wait(const char* operation) {
        if (!pending) return;
        projection.join(streams[0], pending);
        hip_require(hipStreamSynchronize(streams[0]), operation);
        pending = 0;
    }
    ~SealWork() {
        if (pending) for (unsigned i = 0; i < lanes; ++i)
            if (pending & (1u << i)) (void)hipStreamSynchronize(streams[i]);
        if (device && device != scratch) (void)hipFree(device);
        if (host) (void)hipHostFree(host);
    }
};

struct SealCopy {
    const uint8_t* src;
    uint8_t* dst;
    size_t bytes;
    size_t split;
    size_t skip;
};

// One plane per grid row; the exact planes copy only the sink and recent
// spans, never a discarded interior row. Basis/means are contiguous copies.
struct SealCopies { SealCopy planes[8]; };

__global__ void hachi_copy_seal(SealCopies copies, int* cutoff, int end) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto copy = copies.planes[blockIdx.y];
    if (!i && !blockIdx.y) *cutoff = end;
    if (i < copy.bytes) copy.dst[i] = copy.src[i + (i >= copy.split ? copy.skip : 0)];
}

static Config normalize_cfg_for_kv_heads(const Config& raw, int kv_heads) {
    if (kv_heads != 1) return raw;
    Config out = raw;
    out.auto_route = false;
    if (out.scb_head >= 0) {
        out.scb_head = 0;
        out.eb_head = -1;
    } else if (out.eb_head >= 0) {
        out.eb_head = 0;
        out.scb_head = -1;
    }
    return out;
}

bool run_seal(SealInput& input, SealWork& work, SealPlan& plan, SealPhase phase,
              uint8_t*& slab, bool batched, int dim, int kv_heads, int64_t seal_end,
              turbo3::KvCodec codec, const Config& raw_cfg, int heads, float scale,
              int64_t max_end) {
    const Config cfg = normalize_cfg_for_kv_heads(raw_cfg, kv_heads);
    auto& st = *input.state;
    const auto* k_codes = input.k;
    const auto* k_scales = input.ks;
    const auto* v_blocks = input.v;
    const auto* v_scales = input.vs;
    const auto& rope_params = input.rope;
    const float* obs_q_rot = input.obs;
    const int obs_q_count = input.obs_count, obs_pos_start = input.obs_start;
    const auto decline = [seal_end](const char* reason) {
        std::fprintf(stderr, "[herd-hachi] seal declined: %s (seal_end=%lld)\n",
                     reason, static_cast<long long>(seal_end));
        return false;
    };
    const int n_rot = rope_params.active() ? rope_params.n_rot : 0;
    const int nope = kHeadDim - n_rot;
    if (dim != kHeadDim || (kv_heads != 1 && kv_heads != 2)) return decline("unsupported KV geometry");
    if (!k_codes || !v_blocks) return decline("missing K or V codes");
    if ((codec == herd::turbo3::KvCodec::kSaw4K4V && (!k_scales || !v_scales)) ||
        (codec == herd::turbo3::KvCodec::kTurbo3V && !k_scales))
        return decline("missing KV scales");
    if (codec != herd::turbo3::KvCodec::kSaw4K4V &&
        codec != herd::turbo3::KvCodec::kTurbo4K3V &&
        codec != herd::turbo3::KvCodec::kTurbo3V) return decline("unsupported KV codec");
    if (cfg.eb_head >= 0 && (!(cfg.eb_keep_ratio >= 0.0f) || cfg.eb_keep_ratio > 1.0f))
        return decline("invalid EB retention ratio");
    if (cfg.scb_head < -1 || cfg.scb_head >= kv_heads ||
        cfg.eb_head < -1 || cfg.eb_head >= kv_heads ||
        (cfg.scb_head >= 0 && cfg.scb_head == cfg.eb_head))
        return decline("invalid SCB/EB head assignments");
    if (cfg.sink < 0 || cfg.recent < 0 || seal_end <= 0 ||
        seal_end > std::numeric_limits<int>::max()) return decline("invalid seal range");
    const int64_t mid64 = seal_end - int64_t(cfg.sink) - int64_t(cfg.recent);
    if (mid64 < 32 || mid64 > std::numeric_limits<int>::max() - kChunkRows)
        return decline("unsupported middle length");
    const int mid_len = int(mid64);

    const int rank_k = (cfg.scb_head >= 0)
        ? std::min(std::min(cfg.scb_rank_k, mid_len), nope) : 0;
    const int rank_v = (cfg.scb_head >= 0)
        ? std::min(std::min(cfg.scb_rank_v, mid_len), kMaxRank) : 0;
    const bool want_scb = rank_v > 0 && (rank_k > 0 || nope == 0);
    const bool want_eb = cfg.eb_head >= 0;
    if (!want_scb && !want_eb) return decline("no compressible head");

    const bool use_obs = want_eb && obs_q_rot != nullptr && obs_q_count > 0;
    if (use_obs && (heads <= 0 || (heads % kv_heads) != 0 ||
                    !std::isfinite(scale) || scale <= 0.0f)) return decline("invalid EB observation geometry");
    const int obs_n = use_obs ? std::min(obs_q_count, kMaxObsQueries) : 0;
    const int ops = (obs_pos_start >= 0) ? obs_pos_start : int(seal_end) - obs_n;

    const int codec_id = int(codec);
    const bool auto_route = want_scb && want_eb && cfg.auto_route;
    const size_t k_basis_cells = size_t(nope) * rank_k;
    const size_t v_basis_cells = size_t(kHeadDim) * rank_v;
    const bool adaptive_eb = use_obs && cfg.eb_keep_ratio == 0.0f;
    const double ratio = cfg.eb_keep_ratio == 0.0f ? 0.50 : cfg.eb_keep_ratio;
    const int max_eb_kept = want_eb ? std::max(16, int(std::ceil(mid_len * ratio))) : 0;
    int head_k_code_stride = 0;
    int head_k_scale_stride = 0;
    int head_v_block_stride = 0;
    int head_v_scale_stride = 0;
    eb_strides_for_codec(codec, head_k_code_stride, head_k_scale_stride,
                         head_v_block_stride, head_v_scale_stride);
    const int eb_k_code_stride = want_eb ? head_k_code_stride : 0;
    const int eb_k_scale_stride = want_eb ? head_k_scale_stride : 0;
    const int eb_v_block_stride = want_eb ? head_v_block_stride : 0;
    const int eb_v_scale_stride = want_eb ? head_v_scale_stride : 0;

    const int exact_recent = int(seal_end - int64_t(cfg.sink) - int64_t(mid_len));
    const int exact_rows = cfg.sink + exact_recent;
    const int exact_k_code_stride = exact_rows > 0 ? head_k_code_stride * kv_heads : 0;
    const int exact_k_scale_stride = exact_rows > 0 ? head_k_scale_stride * kv_heads : 0;
    const int exact_v_block_stride = exact_rows > 0 ? head_v_block_stride * kv_heads : 0;
    const int exact_v_scale_stride = exact_rows > 0 ? head_v_scale_stride * kv_heads : 0;

    // Size SCB, compact EB, and exact sink+recent before admission.
    // Re-sealing within existing capacities preserves all device pointers (HIP Graph safe).
    const bool need_scb_realloc = want_scb && (
        (rank_k && (!st.d_vk || !st.d_ak_q || !st.d_ak_scale)) ||
        (n_rot && (!st.d_rope_codes || !st.d_rope_scales)) || n_rot != st.cap_rope_dims ||
        !st.d_vv || !st.d_av_q || !st.d_av_scale || !st.d_mu_k || !st.d_mu_v ||
        mid_len > st.cap_mid || rank_k > st.cap_rank_k || rank_v > st.cap_rank_v);
    const auto needs_eb_bank = [&](int rows) {
        return want_eb && (!st.d_eb_rows || !st.d_eb_k_codes || !st.d_eb_v_blocks ||
            (eb_k_scale_stride > 0 && !st.d_eb_k_scales) ||
            (eb_v_scale_stride > 0 && !st.d_eb_v_scales) || rows > st.cap_eb ||
            eb_k_code_stride > st.cap_eb_k_code_stride || eb_k_scale_stride > st.cap_eb_k_scale_stride ||
            eb_v_block_stride > st.cap_eb_v_block_stride || eb_v_scale_stride > st.cap_eb_v_scale_stride);
    };
    const bool need_exact_realloc = (exact_rows > 0) && (
        !st.d_exact_k_codes || !st.d_exact_v_blocks ||
        (exact_k_scale_stride > 0 && !st.d_exact_k_scales) ||
        (exact_v_scale_stride > 0 && !st.d_exact_v_scales) ||
        exact_rows > st.cap_exact ||
        exact_k_code_stride > st.cap_exact_k_code_stride ||
        exact_k_scale_stride > st.cap_exact_k_scale_stride ||
        exact_v_block_stride > st.cap_exact_v_block_stride ||
        exact_v_scale_stride > st.cap_exact_v_scale_stride);

    const auto scb_alloc = scb_sizes(mid_len, want_scb ? rank_k : 0, want_scb ? rank_v : 0, n_rot);
    const auto eb_alloc = [&](int rows) {
        return eb_sizes(rows, eb_k_code_stride, eb_k_scale_stride, eb_v_block_stride, eb_v_scale_stride);
    };
    const auto exact_alloc = plane_sizes(exact_rows, exact_k_code_stride, exact_k_scale_stride,
                                         exact_v_block_stride, exact_v_scale_stride);
    // Charge the owner for the planned prefix retirement and any graph tail.
    // Fixed ratios can be checked before processing. For adaptive EB, the
    // minimum bank gives an early rejection and the selected bank is checked
    // again before any persistent allocation or change to published state.
    // A slot's mappings cannot change between Register and Select; retirement
    // is after projection. Use the same physical budget for both EB checks.
    if (phase == SealPhase::Register && want_scb && want_eb) {
        const void* const bases[]{k_codes, k_scales, v_blocks, v_scales};
        plan.budget = vmm::seal_budget(bases, std::size(bases), size_t(seal_end),
                                       batched ? 0 : input.graph_tail_rows);
    }
    const auto& budget = plan.budget;
    const auto admit = [&](int rows) {
        if (!budget.uses_vmm) return true;
        const size_t bank = sizeof(int) +
            (need_scb_realloc ? bank_bytes(scb_alloc) : bank_bytes(scb_sizes(
                st.cap_mid, st.cap_rank_k, st.cap_rank_v, st.cap_rope_dims))) +
            (needs_eb_bank(rows) ? bank_bytes(eb_alloc(rows)) : bank_bytes(eb_sizes(st.cap_eb,
                st.cap_eb_k_code_stride, st.cap_eb_k_scale_stride, st.cap_eb_v_block_stride,
                st.cap_eb_v_scale_stride))) +
            (need_exact_realloc ? bank_bytes(exact_alloc) : bank_bytes(plane_sizes(st.cap_exact,
                st.cap_exact_k_code_stride, st.cap_exact_k_scale_stride, st.cap_exact_v_block_stride,
                st.cap_exact_v_scale_stride)));
        if (budget.admits(bank)) return true;
        input.declined = SealDecline::VramBudget;
        const auto net = int64_t(budget.released) - int64_t(budget.tail) - int64_t(bank);
        std::fprintf(stderr, "[herd-hachi] seal declined: net_vram=%lldB (seal_end=%lld, released=%zuB, bank=%zuB, tail=%zuB)\n",
                     static_cast<long long>(net), static_cast<long long>(seal_end),
                     budget.released, bank, budget.tail);
        return false;
    };
    if (phase == SealPhase::Register &&
        !admit(adaptive_eb ? eb_retention_floor(mid_len) : max_eb_kept)) return false;

    const size_t factor_cells = k_basis_cells + v_basis_cells + 4 * kHeadDim;
    const size_t saved_cells = want_scb ? (auto_route ? 2 : 1) * (factor_cells + 2) : 0;
    constexpr size_t gram_cells = size_t(kHeadDim) * kHeadDim;
    constexpr size_t aux = kHeadDim + 2;
    const int gram_parts = saved_cells <= kSealArenaCells - 8 * gram_cells - (kSealSlabRows + 9) * kHeadDim - kSealSlabRows ? 8 : 4;
    const int slab_rows = std::min(mid_len, kSealSlabRows);
    const auto eigen_cells = [](int dim, int rank) -> size_t {
        if (!rank || rank == kHeadDim) return 0;
        const int panel = std::min(rank + kOversample, dim);
        return size_t(dim) * rank + 2 * size_t(panel) * (dim + panel) + ritz_rotation_cells(panel);
    };
    const size_t gram_phase = want_scb ? std::max({
        gram_cells * gram_parts + size_t(slab_rows + gram_parts + 1) * kHeadDim + slab_rows,
        gram_cells + aux + eigen_cells(kHeadDim, rank_v),
        size_t(nope) * nope + aux + eigen_cells(nope, rank_k)}) : 0;
    const int hpb = use_obs ? heads / kv_heads : 0;
    const size_t obs_cells = size_t(obs_n) * hpb;
    const size_t stats_cells = (kEbTiles + 1) * obs_cells;
    static_assert(sizeof(EbStats) == 2 * sizeof(float) && alignof(EbStats) == alignof(float));
    const size_t eb_phase = want_eb ? 2 * stats_cells : 0;
    const size_t scratch_bytes = (saved_cells + std::max(gram_phase, eb_phase)) * sizeof(float);
    if (scratch_bytes > (size_t(4) << 20)) return decline("device scratch exceeds 4 MiB");
    const bool two_heads = cfg.auto_route && cfg.scb_head >= 0 && want_eb;
    const size_t score_cells = want_eb ? size_t(mid_len) * (two_heads ? 2 : 1) : 0;
    if (phase == SealPhase::Register) {
        // Split-RoPE can shrink K's basis on individual layers. Use a common
        // stride sized for full K so mixed RoPE geometry can share this arena.
        const int max_mid = int(max_end - cfg.sink - cfg.recent);
        const int rk = std::clamp(cfg.scb_rank_k, 0, std::min(max_mid, kHeadDim));
        const int rv = std::clamp(cfg.scb_rank_v, 0, std::min(max_mid, kHeadDim));
        const size_t factors = cfg.scb_head >= 0 ? (two_heads ? 2 : 1) *
            (size_t(kHeadDim) * (rk + rv) + 4 * kHeadDim) : 0;
        work.assign(plan, 4 + (want_eb ? size_t(max_mid) * (two_heads ? 2 : 1) : 0), factors);
        plan.source = {k_codes, k_scales, v_blocks, v_scales};
        plan.query = obs_q_rot;
        plan.obs_n = obs_n;
        plan.obs_start = ops;
        plan.score_cells = score_cells;
        plan.rot = n_rot;
        plan.rk = want_scb ? rank_k : 0;
        plan.rv = want_scb ? rank_v : 0;
        plan.mid = mid_len;
        plan.parts = mid_len >= kSealSlabRows ? gram_parts : 1;
        plan.auto_route = auto_route;
        plan.energy = auto_route && !use_obs;
        return true;
    }
    auto* explained = reinterpret_cast<float (*)[2]>(plan.readback);
    float* per_head_eb_scores[2]{};
    if (auto_route) {
        per_head_eb_scores[0] = plan.readback + 4;
        per_head_eb_scores[1] = per_head_eb_scores[0] + mid_len;
    } else if (want_eb) per_head_eb_scores[cfg.eb_head] = plan.readback + 4;
    const auto s = work.streams[plan.lane];
    auto factor = [&](int head) { return plan.factors + (auto_route ? head : 0) * factor_cells; };
    auto factor_mean = [&](int head) { return factor(head) + k_basis_cells + v_basis_cells; };
    auto factor_scale = [&](int head) { return factor_mean(head) + 2 * kHeadDim; };






    if (phase == SealPhase::Select) {
        if (want_scb && (!std::isfinite(explained[auto_route ? 0 : cfg.scb_head][0]) ||
                         !std::isfinite(explained[auto_route ? 0 : cfg.scb_head][1]) ||
                         (auto_route && (!std::isfinite(explained[1][0]) ||
                                         !std::isfinite(explained[1][1])))))
            return decline("non-finite SCB Gram or eigensolve");
        auto& candidate_rows = work.selection;
        if (want_eb) {
            const int first = auto_route ? 0 : cfg.eb_head;
            const int end = auto_route ? kv_heads : first + 1;
            for (int head = first; head < end; ++head) {
                float* scores = per_head_eb_scores[head];
                auto& rows = candidate_rows[head];
                if (!std::all_of(scores, scores + mid_len, [](float v) { return std::isfinite(v); }))
                    return decline("non-finite EB scores");
                auto& pooled = work.pooled;
                if (adaptive_eb) {
                    pooled.assign(scores, scores + mid_len);
                    pool5_avg(pooled.data(), mid_len);
                } else if (use_obs) pool5_avg(scores, mid_len);
                const double total = std::accumulate(scores, scores + mid_len, 0.0);
                select_eb_rows(adaptive_eb ? pooled.data() : scores, adaptive_eb ? scores : nullptr,
                               total, mid_len, cfg.sink, max_eb_kept, rows);
                double kept = 0.0;
                for (int32_t row : rows) kept += double(scores[row - cfg.sink]);
                plan.mass_valid[head] = total > 0.0;
                plan.mass[head] = total > 0.0 ? float(kept / total) : 0.0f;
            }
        }

        int eff_scb_head = cfg.scb_head;
        int eff_eb_head = cfg.eb_head;
        if (auto_route) {
            float err_scb[2], err_eb[2];
            for (int head = 0; head < 2; ++head) {
                err_scb[head] = 0.5f * (1.0f - explained[head][0]) +
                                0.5f * (1.0f - explained[head][1]);
                err_eb[head] = 1.0f - plan.mass[head];
            }
            eff_scb_head = route_two_heads(err_scb, err_eb);
            eff_eb_head = 1 - eff_scb_head;
        }

        // Use the chosen candidate's already-pooled scores/top-k and solved basis.
        const auto& selected = candidate_rows[want_eb ? eff_eb_head : 0];
        const int eb_kept = plan.kept = want_eb ? int(selected.size()) : 0;
        if (adaptive_eb && !admit(eb_kept)) return false;
        plan.scb_head = eff_scb_head;
        plan.eb_head = eff_eb_head;
        if (batched) {
            plan.bytes = bank_align(sizeof(int)) +
                (want_scb ? bank_align(bank_bytes(scb_alloc)) : 0) +
                (eb_kept ? bank_align(bank_bytes(eb_alloc(eb_kept))) : 0) +
                (exact_rows ? bank_align(bank_bytes(exact_alloc)) : 0);
        }
        if (eb_kept) std::memcpy(plan.readback + 4, selected.data(), size_t(eb_kept) * sizeof(int32_t));
        return true;
    }

    const int eff_scb_head = plan.scb_head;
    const int eff_eb_head = plan.eb_head;
    const int eb_kept = plan.kept;
    const float eb_mass = want_eb ? plan.mass[eff_eb_head] : 0.0f;
    const float eb_mass_scb_head = auto_route && plan.mass_valid[eff_scb_head]
        ? plan.mass[eff_scb_head] : eb_mass;
    const float eb_mass_eb_head = eb_mass;
    const float ev_k = want_scb ? explained[eff_scb_head][0] : 0.0f;
    const float ev_v = want_scb ? explained[eff_scb_head][1] : 0.0f;

    if (need_scb_realloc) {
        free_scb(st);
        alloc_bank(slab, scb_alloc, "malloc Hachi SCB bank", st.d_vv, st.d_vk, st.d_mu_k, st.d_mu_v,
                   st.d_ak_q, st.d_ak_scale, st.d_av_q, st.d_av_scale, st.d_rope_codes, st.d_rope_scales);
        st.cap_mid = mid_len;
        st.cap_rope_dims = n_rot;
        st.cap_rank_k = rank_k;
        st.cap_rank_v = rank_v;
    }
    if (needs_eb_bank(eb_kept)) {
        free_eb(st);
        alloc_bank(slab, eb_alloc(eb_kept), "malloc Hachi EB bank", st.d_eb_rows, st.d_eb_k_codes,
                   st.d_eb_k_scales, st.d_eb_v_blocks, st.d_eb_v_scales);
        st.cap_eb = eb_kept;
        st.cap_eb_k_code_stride = eb_k_code_stride;
        st.cap_eb_k_scale_stride = eb_k_scale_stride;
        st.cap_eb_v_block_stride = eb_v_block_stride;
        st.cap_eb_v_scale_stride = eb_v_scale_stride;
    }
    if (need_exact_realloc) {
        free_exact(st);
        alloc_bank(slab, exact_alloc, "malloc Hachi exact bank", st.d_exact_k_codes,
                   st.d_exact_k_scales, st.d_exact_v_blocks, st.d_exact_v_scales);
        st.cap_exact = exact_rows;
        st.cap_exact_k_code_stride = exact_k_code_stride;
        st.cap_exact_k_scale_stride = exact_k_scale_stride;
        st.cap_exact_v_block_stride = exact_v_block_stride;
        st.cap_exact_v_scale_stride = exact_v_scale_stride;
    }

    if (slab) {
        st.d_seal_end = reinterpret_cast<int*>(slab);
        slab += bank_align(sizeof(int));
    } else if (!st.d_seal_end) {
        hip_require(hipMalloc(&st.d_seal_end, sizeof(int)), "malloc seal cutoff");
    }
    SealCopies copies{};
    unsigned ncopy = 0;
    size_t largest = 0;
    const auto copy = [&](const void* src, void* dst, size_t bytes, size_t split = 0, size_t skip = 0) {
        if (!bytes) return;
        copies.planes[ncopy++] = {static_cast<const uint8_t*>(src), static_cast<uint8_t*>(dst), bytes, split, skip};
        largest = std::max(largest, bytes);
    };
    const auto exact = [&](const void* src, void* dst, size_t row) {
        copy(src, dst, row * exact_rows, row * cfg.sink, row * mid_len);
    };
    exact(k_codes, st.d_exact_k_codes, exact_k_code_stride);
    exact(k_scales, st.d_exact_k_scales, exact_k_scale_stride * sizeof(uint16_t));
    exact(v_blocks, st.d_exact_v_blocks, exact_v_block_stride);
    exact(v_scales, st.d_exact_v_scales, exact_v_scale_stride * sizeof(uint16_t));
    const float* const chosen = want_scb ? factor(eff_scb_head) : nullptr;
    const float* const mean = want_scb ? factor_mean(eff_scb_head) : nullptr;
    if (want_scb) {
        copy(chosen, st.d_vk, k_basis_cells * sizeof(float));
        copy(chosen + k_basis_cells, st.d_vv, v_basis_cells * sizeof(float));
        copy(mean, st.d_mu_k, kHeadDim * sizeof(float));
        copy(mean + kHeadDim, st.d_mu_v, kHeadDim * sizeof(float));
    }
    work.pending |= 1u << plan.lane;
    hachi_copy_seal<<<dim3(std::max<size_t>(1, (largest + 255) / 256), std::max(1u, ncopy)), 256, 0, s>>>(
        copies, st.d_seal_end, int(seal_end));
    hip_require(hipGetLastError(), "Hachi seal cutoff and bank copies");
    if (want_scb) {
        const float* const d_csk = factor_scale(eff_scb_head);
        const float* const d_csv = d_csk + kHeadDim;
        if (kv_heads == 2 && codec == herd::turbo3::KvCodec::kSaw4K4V && n_rot == 64 && rank_v == 96 &&
            (rank_k == 48 || rank_k == 64 || rank_k == 80)) {
            const auto project = rank_k == 80 ? hachi_project_saw64<80> :
                rank_k == 64 ? hachi_project_saw64<64> : hachi_project_saw64<48>;
            project<<<(mid_len + 3) / 4, 256, 0, s>>>(
                k_codes, k_scales, v_blocks, v_scales, st.d_vk, st.d_vv, st.d_mu_k, st.d_mu_v, d_csk, d_csv,
                st.d_ak_q, st.d_ak_scale, st.d_av_q, st.d_av_scale,
                st.d_rope_codes, st.d_rope_scales, eff_scb_head, cfg.sink, mid_len);
        } else {
            hachi_project_kernel<<<mid_len, 256, 0, s>>>(
                k_codes, k_scales, v_blocks, v_scales, st.d_vk, st.d_vv, st.d_mu_k, st.d_mu_v, d_csk, d_csv,
                st.d_ak_q, st.d_ak_scale, st.d_av_q, st.d_av_scale,
                st.d_rope_codes, st.d_rope_scales, kv_heads, eff_scb_head, cfg.sink,
                rank_k, rank_v, codec_id, n_rot);
        }
        hip_require(hipGetLastError(), "hachi_project_kernel launch");
    }
    if (eb_kept > 0) {
        const auto* selected = reinterpret_cast<const int32_t*>(plan.readback + 4);
        hip_require(hipMemcpyAsync(st.d_eb_rows, selected, size_t(eb_kept) * sizeof(int32_t),
            hipMemcpyHostToDevice, s), "upload selected EB rows");
        hachi_gather_eb_kernel<<<dim3(eb_kept), dim3(256), 0, s>>>(
            k_codes, k_scales, v_blocks, v_scales, st.d_eb_rows,
            st.d_eb_k_codes, st.d_eb_k_scales, st.d_eb_v_blocks, st.d_eb_v_scales,
            kv_heads, eff_eb_head, eb_kept,
            eb_k_code_stride, eb_k_scale_stride, eb_v_block_stride, eb_v_scale_stride);
        hip_require(hipGetLastError(), "hachi_gather_eb_kernel launch");
    }

    st.sealed = true;
    st.seal_end = seal_end;
    st.initial_seal_end = seal_end;
    st.sink = cfg.sink;
    st.mid_len = mid_len;
    st.scb_rank_k = want_scb ? rank_k : 0;
    st.scb_rank_v = want_scb ? rank_v : 0;
    st.scb_head = eff_scb_head;
    st.eb_head = eff_eb_head;
    st.eb_kept = eb_kept;
    st.exact_recent = exact_recent;
    st.codec = codec;
    st.rope_n_rot = n_rot;
    st.rope_theta_scale = n_rot ? rope_params.theta_scale : 0.0f;
    st.ev_k = ev_k;
    st.ev_v = ev_v;
    st.eb_mass = eb_mass;
    st.eb_mass_scb_head = eb_mass_scb_head;
    st.eb_mass_eb_head = eb_mass_eb_head;
    st.eb_k_code_stride = eb_k_code_stride;
    st.eb_k_scale_stride = eb_k_scale_stride;
    st.eb_v_block_stride = eb_v_block_stride;
    st.eb_v_scale_stride = eb_v_scale_stride;
    st.exact_k_code_stride = exact_k_code_stride;
    st.exact_k_scale_stride = exact_k_scale_stride;
    st.exact_v_block_stride = exact_v_block_stride;
    st.exact_v_scale_stride = exact_v_scale_stride;
    input.succeeded = true;
    return true;
}

void enqueue_seal_gram(SealWork& work, SealPlan* const* jobs, int count, int first_head, int nheads,
                       int sink, int kv_heads, int codec, bool value) {
    const auto& job = *jobs[0];
    const int dim = value ? kHeadDim : kHeadDim - job.rot;
    const int rank = value ? job.rv : job.rk;
    const int rot = value ? 0 : job.rot;
    const int parts = job.parts, mid = job.mid;
    const int tiles = (dim + kGramTile - 1) / kGramTile;
    const size_t kcells = size_t(kHeadDim - job.rot) * job.rk;
    const size_t vcells = size_t(kHeadDim) * job.rv;
    GramBatch batch{};
    PackedBasisBatch packed{};
    batch.stride = packed.stride = kSealArenaCells;
    for (int j = 0; j < count; ++j) {
        const auto& p = *jobs[j];
        batch.source[j] = p.source;
        for (int kh = 0; kh < nheads; ++kh) {
            const int at = kh * count + j;
            auto* factors = p.factors + kh * (kcells + vcells + 4 * kHeadDim);
            batch.mean[at] = factors + kcells + vcells + (value ? kHeadDim : 0);
            packed.basis[at] = factors + (value ? kcells : 0);
            packed.scales[at] = batch.mean[at] + 2 * kHeadDim;
            packed.explained[at] = p.device_scores + 2 * (first_head + kh) + value;
        }
    }
    float* const gram = work.device;
    float* const sums = gram + size_t(parts) * dim * dim;
    float* const anchor = sums + parts * kHeadDim;
    float* const slab = anchor + kHeadDim;
    const auto s = work.streams[0];
    work.pending |= 1u;
    hachi_stage_gram<<<dim3(1, count, nheads), kHeadDim, 0, s>>>(anchor, nullptr, kv_heads, first_head, sink, rot, codec, value, batch);
    for (int first = 0; first < mid;) {
        const int rows = std::min(kSealSlabRows, mid - first);
        if (value) for (int kh = 0; kh < nheads; ++kh)
            for (int j = 0; j < count; ++j) if (jobs[j]->energy)
                batch.energy[kh * count + j] = jobs[j]->device_scores + 4 + kh * size_t(mid) + first;
        hachi_stage_gram<<<dim3(rows, count, nheads), kHeadDim, 0, s>>>(slab, anchor, kv_heads, first_head, sink + first, rot, codec, value, batch);
        hachi_gram_moments<<<dim3(tiles + 1, std::max(1, tiles), parts * count * nheads), 256, 0, s>>>(
            slab, gram, sums, rows, dim, first != 0, parts, batch.stride);
        first += rows;
    }
    hachi_center_gram<<<dim3(std::max(1, tiles), 1, count * nheads), kHeadDim, 0, s>>>(gram, sums, anchor,
        dim, parts, mid, batch);
    float* const eig = gram + size_t(dim) * dim;
    float* const trace = eig + kHeadDim;
    float* const shift = trace + 1;
    float* const phase = shift + 1;
    const dim3 grid(1, 1, count * nheads);
    hachi_prepare_gram<<<grid, kHeadDim, 0, s>>>(gram, trace, shift, rank, dim, !value, batch);
    if (rank == kHeadDim) hachi_full_basis_scales<<<grid, kHeadDim, 0, s>>>(gram, eig, batch.stride);
    else if (rank) enqueue_subspace(gram, eig, phase, phase + size_t(dim) * rank,
                                    shift, rank, dim, s, count * nheads, batch.stride);
    hachi_pack_basis<<<grid, kHeadDim, 0, s>>>(phase, eig, trace,
        rank, dim, mid, packed);
    hip_require(hipGetLastError(), "batched Gram and Ritz solve");
}

void enqueue_seal_eb(SealWork& work, SealPlan* const* jobs, int count, int first_head, int nheads,
                     int sink, int heads, int kv_heads, int end, float scale, int codec) {
    const auto& job = *jobs[0];
    const int mid = job.mid, obs = job.obs_n, hpb = heads / kv_heads;
    const auto s = work.streams[0];
    work.pending |= 1u;
    if (!obs) {
        for (int j = 0; j < count; ++j) {
            const auto& p = *jobs[j];
            const auto src = p.source;
            hachi_eb_energy_kernel<<<mid, 256, 0, s>>>(src.k, src.ks, src.v, src.vs,
                p.device_scores + 4, kv_heads, first_head, sink, mid, codec);
        }
    } else {
        EbBatch batch{};
        batch.stride = kSealArenaCells / 2;
        batch.layers = count;
        batch.sink = sink;
        batch.mid = mid;
        for (int j = 0; j < count; ++j) {
            const auto& p = *jobs[j];
            batch.source[j] = p.source;
            batch.query[j] = p.query;
            batch.start[j] = p.obs_start;
            for (int kh = 0; kh < nheads; ++kh)
                batch.score[kh * count + j] = p.device_scores + 4 + kh * size_t(mid);
        }
        auto* const partials = reinterpret_cast<EbStats*>(work.device);
        auto* const stats = partials + size_t(kEbTiles) * obs * hpb;
        const bool saw = codec == int(turbo3::KvCodec::kSaw4K4V);
        const bool grouped_saw = saw && hpb % 4 == 0;
        const int head_tiles = grouped_saw ? hpb / 4 : hpb;
        const auto tile_stats = grouped_saw ? hachi_eb_tile_stats<4, true>
            : (saw ? hachi_eb_tile_stats<1, true> : hachi_eb_tile_stats<1>);
        const size_t arena_cells = size_t(work.batch) * work.analysis_heads * kSealArenaCells;
        const size_t cache_stride = size_t(obs) * hpb * mid;
        const size_t cache_jobs = arena_cells / (kSealArenaCells + cache_stride) / nheads;
        for (int base = 0; base < count;) {
            const int layers = cache_jobs ? std::min<size_t>(count - base, cache_jobs) : count;
            EbBatch sub{};
            sub.layers = layers;
            sub.sink = sink;
            sub.mid = mid;
            sub.stride = batch.stride;
            sub.logits = cache_jobs ? work.device + layers * nheads * kSealArenaCells : nullptr;
            for (int j = 0; j < layers; ++j) {
                sub.source[j] = batch.source[base + j];
                sub.query[j] = batch.query[base + j];
                sub.start[j] = batch.start[base + j];
                for (int kh = 0; kh < nheads; ++kh)
                    sub.score[kh * layers + j] = batch.score[kh * count + base + j];
            }
            tile_stats<<<dim3(obs, kEbTiles, head_tiles * layers * nheads), 256, 0, s>>>(nullptr, 0, nullptr, nullptr,
                partials, heads, kv_heads, first_head, end, scale, codec, sub, head_tiles);
            hachi_eb_merge_stats<<<dim3(obs, layers, nheads), 32, 0, s>>>(partials, stats, hpb, sub.stride);
            if (sub.logits) {
                hachi_eb_reuse_scores<<<dim3((mid + 255) / 256, layers, nheads), 256, 0, s>>>(stats, hpb, obs, end, sub);
            } else {
                const auto score = saw ? hachi_eb_scores<true> : hachi_eb_scores<false>;
                score<<<dim3(1 + (mid - 1) / kEbRowsPerBlock, layers, nheads), 256, 0, s>>>(nullptr, 0, nullptr, nullptr,
                    stats, nullptr, heads, kv_heads, first_head, obs, sink, mid, end, scale, codec, sub);
            }
            base += layers;
        }
    }
    hip_require(hipGetLastError(), "batched EB scores");
}

void seal_group(const SealSlot* slots, size_t count, bool batched, int dim, int kv_heads,
                turbo3::KvCodec codec, const Config& raw_cfg, void* stream, int heads, float scale,
                SealRetire retire, void* context, float* scratch, size_t scratch_floats,
                SealProjectionStreams* projection) {
    const Config cfg = normalize_cfg_for_kv_heads(raw_cfg, kv_heads);
    int64_t max_end = 0;
    size_t max_layers = 0;
    for (size_t j = 0; j < count; ++j) if (slots[j].count) {
        max_end = std::max(max_end, slots[j].end);
        max_layers = std::max(max_layers, slots[j].count);
    }
    if (!max_layers) return;
    std::shared_ptr<vmm::VmmBlock> block;
    const unsigned analysis_heads = cfg.auto_route && cfg.scb_head >= 0 && cfg.eb_head >= 0 ? 2 : 1;
    SealWork work{reinterpret_cast<hipStream_t>(stream), max_layers, scratch, scratch_floats,
                  analysis_heads, projection};
    std::vector<SealPlan> plans(max_layers);
    const auto analyze = [&](const SealSlot& slot) {
        work.next = 0;
        uint8_t* unused = nullptr;
        for (size_t i = 0; i < slot.count; ++i) {
            plans[i] = {};
            if (!run_seal(slot.inputs[i], work, plans[i], SealPhase::Register, unused, batched,
                          dim, kv_heads, slot.end, codec, cfg, heads, scale, max_end)) plans[i].readback = nullptr;
        }
        // Scores are lane-local and reused only after each wave's readback.
        for (size_t first = 0; first < slot.count;) {
            size_t end = first;
            unsigned active = 0;
            for (; end < slot.count && active < work.batch; ++end) active += plans[end].readback != nullptr;
            for (size_t i = first; i < end; ++i) {
                auto& plan = plans[i];
                if (!plan.readback || !plan.rv || plan.gram_queued) continue;
                SealPlan* jobs[kSealBatch];
                int batch = 0;
                for (size_t j = i; j < end; ++j) {
                    auto& p = plans[j];
                    if (p.readback && p.rot == plan.rot && p.rk == plan.rk && p.rv == plan.rv &&
                        p.auto_route == plan.auto_route && p.parts == plan.parts) {
                        jobs[batch++] = &p;
                        p.gram_queued = true;
                    }
                }
                const int head = plan.auto_route ? 0 : cfg.scb_head, nheads = plan.auto_route ? kv_heads : 1;
                enqueue_seal_gram(work, jobs, batch, head, nheads, cfg.sink, kv_heads, int(codec), false);
                enqueue_seal_gram(work, jobs, batch, head, nheads, cfg.sink, kv_heads, int(codec), true);
            }
            for (size_t i = first; i < end; ++i) {
                auto& plan = plans[i];
                if (!plan.readback || !plan.score_cells || plan.energy || plan.eb_queued) continue;
                SealPlan* jobs[kSealBatch];
                int batch = 0;
                for (size_t j = i; j < end; ++j) {
                    auto& p = plans[j];
                    if (p.readback && p.score_cells && !p.energy && p.obs_n == plan.obs_n &&
                        p.auto_route == plan.auto_route) {
                        jobs[batch++] = &p;
                        p.eb_queued = true;
                    }
                }
                const int head = plan.auto_route ? 0 : cfg.eb_head, nheads = plan.auto_route ? kv_heads : 1;
                enqueue_seal_eb(work, jobs, batch, head, nheads, cfg.sink, heads, kv_heads, int(slot.end), scale, int(codec));
            }
            for (size_t i = first; i < end; ++i) if (plans[i].readback) {
                const auto& p = plans[i];
                work.pending |= 1u;
                hip_require(hipMemcpyAsync(p.readback, p.device_scores, (4 + p.score_cells) * sizeof(float),
                    hipMemcpyDeviceToHost, work.streams[0]), "read seal diagnostics and EB scores");
            }
            first = end;
        }
    };
    analyze(slots[0]);
    for (size_t j = 0; j < count; ++j) {
        const auto& slot = slots[j];
        work.wait("seal diagnostics sync");
        uint8_t* slab = nullptr;
        size_t bytes = 0;
        bool any = false;
        for (size_t i = 0; i < slot.count; ++i) {
            auto& plan = plans[i];
            if (!plan.readback || !run_seal(slot.inputs[i], work, plan, SealPhase::Select, slab, batched,
                                           dim, kv_heads, slot.end, codec, cfg, heads, scale, max_end)) {
                plan.readback = nullptr;
                continue;
            }
            any = true;
            bytes += plan.bytes;
        }
        if (any) {
            if (batched) {
                int device = 0;
                hip_require(hipGetDevice(&device), "seal device");
                block = std::make_shared<vmm::VmmBlock>();
                if (!block->allocate(bytes, device)) throw std::runtime_error("Hachi slot slab allocation failed");
                vmm::settle_mappings(device);
                slab = static_cast<uint8_t*>(block->data());
            }
            for (size_t i = 0; i < slot.count; ++i) if (plans[i].readback) {
                slot.inputs[i].state->slab = block;
                run_seal(slot.inputs[i], work, plans[i], SealPhase::Project, slab, batched,
                         dim, kv_heads, slot.end, codec, cfg, heads, scale, max_end);
            }
            // Source VA and observation buffers are dead only after projection.
            work.wait("seal project sync");
            for (size_t i = 0; i < slot.count; ++i) if (plans[i].readback && !slot.inputs[i].state->decode_workspace)
                slot.inputs[i].state->decode_workspace = acquire_decode_workspace(work.streams[0]);
        }
        // Unmap can drain the analysis stream. Finish retirement before
        // queueing the next slot, still with at most one unreclaimed slab.
        if (retire) retire(context, j, block ? block->bytes() : 0);
        block.reset();
        if (j + 1 < count) analyze(slots[j + 1]);
    }
}
} // namespace
