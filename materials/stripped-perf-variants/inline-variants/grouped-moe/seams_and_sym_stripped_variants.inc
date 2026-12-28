// Verbatim archive of stripped performance variants from grouped-moe seams & sym files.
// Files covered: decode.cu, musa_weight_upload.hpp, musa_bgen_profile.hpp,
// rocm_tp3_draft_commit_host.hpp, rocm_tp3_draft_commit_test.cpp, musa_sym_pp.hip,
// musa_sym_tp2.hip, musa_sym_tp3.hpp, musa_sym_tp3.hip, seams.cpp.
// Preserved for provenance and reference only; not compiled.

// === HERD_MUSA_DF2_DUAL / HERD_MUSA_TP2_DENSE (STRIP_LOSER_OFF, features/grouped-moe/src/decode.cu:6) ===
#include "musa_fast_dflash2.hip"
#include "musa_tp2.hip"

// === HERD_MUSA_LOAD_PINNED (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/musa_weight_upload.hpp:22) ===
    static bool enabled() noexcept {
        const char* v = std::getenv("HERD_MUSA_LOAD_PINNED");
        if (!v || !*v || (v[0] == '0' && !v[1])) return false;
        if (v[0] == '1' && !v[1]) return true;
        std::fprintf(stderr, "[herd-x103] invalid HERD_MUSA_LOAD_PINNED='%s' (expected unset, '', 0, or 1)\n", v);
        std::abort();
    }

// === HERD_ROCM_TP3_COMMIT_GRAPH / HERD_ROCM_TP3_DRAFT_QSA_PAIR / HERD_ROCM_TP3_DRAFT_SKIP_DEAD_SHARED / HERD_ROCM_TP3_DRAFT_PARALLEL_PROLOGUE (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/rocm_tp3_draft_commit_host.hpp:16) ===
inline constexpr const char* kEnvCommitGraph = "HERD_ROCM_TP3_COMMIT_GRAPH";
inline constexpr const char* kEnvDraftQsaPair = "HERD_ROCM_TP3_DRAFT_QSA_PAIR";
inline constexpr const char* kEnvDraftSkipDeadShared = "HERD_ROCM_TP3_DRAFT_SKIP_DEAD_SHARED";
inline constexpr const char* kEnvDraftParallelPrologue = "HERD_ROCM_TP3_DRAFT_PARALLEL_PROLOGUE";


// === HERD_MUSA_SYM_PP / HERD_MUSA_SYM_EP2 / HERD_MUSA_SPLIT_LMHEAD / HERD_MUSA_B2_GPU0_DRAFT (MAKE_UNCONDITIONAL_ON / STRIP_LOSER_OFF, features/grouped-moe/src/musa_sym_pp.hip:1390) ===
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
bool sym_pp_parse_rocm_env_value(const char* v) noexcept {
    if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::fprintf(stderr,
                 "[herd-sym-pp] FATAL: invalid HERD_ROCM_SYM_PP='%s' (expected unset, \"\", '0', or '1')\n",
                 v);
    std::abort();
}

bool sym_pp_enabled_by_env() noexcept {
    static const bool on = sym_pp_parse_rocm_env_value(std::getenv("HERD_ROCM_SYM_PP"));
    return on;
}

bool sym_ep2_enabled_by_env() noexcept { return false; }
bool sym_split_lmhead_enabled_by_env() noexcept { return false; }
bool sym_pp_gpu0_draft_enabled_by_env() noexcept { return false; }
#else
bool sym_pp_enabled_by_env() noexcept {
    const char* v = std::getenv("HERD_MUSA_SYM_PP");
    return !(v && v[0] == '0');
}

bool sym_ep2_enabled_by_env() noexcept {
    const char* v = std::getenv("HERD_MUSA_SYM_EP2");
    return v && v[0] == '1';
}

bool sym_split_lmhead_enabled_by_env() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_SPLIT_LMHEAD");
        return !(v && v[0] == '0');
    }();
    return on;
}

bool sym_pp_gpu0_draft_enabled_by_env() noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_B2_GPU0_DRAFT");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_B2_GPU0_DRAFT='%s' (expected unset, 0, or 1)\n", v);
        std::abort();
    }();
    return enabled;
}
#endif

int sym_tiktok_burst() noexcept {
    const char* v = std::getenv("HERD_MUSA_SYM_TIKTOK_BURST");
    if (!v || !*v) return 64;
    const int n = std::atoi(v);
    return (n < 0) ? 0 : n;
}

// === HERD_MUSA_CDM_OVERLAP / HERD_MUSA_CDM_OVERLAP_LOG (STRIP_LOSER_OFF / CASCADE_STRIP_OFF, features/grouped-moe/src/musa_sym_pp.hip:3797) ===
// ============================================================================
// Wave X93 Campaign 1: Controlled CDM CsFence-Skip Overlap Runtime & Bar-Safe Copy Kernel
// ============================================================================

namespace {

bool parse_cdm_overlap_env(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::fprintf(stderr, "FATAL: invalid %s='%s' (expected unset, '', '0', or '1')\n", name, v);
    std::abort();
}

bool cdm_overlap_env_on() noexcept {
    static const bool s_on = parse_cdm_overlap_env("HERD_MUSA_CDM_OVERLAP");
    return s_on;
}

bool cdm_overlap_log_on() noexcept {
    static const bool s_on = parse_cdm_overlap_env("HERD_MUSA_CDM_OVERLAP_LOG");
    return s_on;
}

#if defined(__MUSA_BUILD__)

using CdmVfn148Fn = int (*)(void* cmdbuf, void* info);

static constexpr uintptr_t kLibMusaVfn148TargetOff = 0x3410e0ULL;

static CdmVfn148Fn g_cdm_orig_vfn148 = nullptr;
static std::atomic<bool> g_cdm_have_ok_ret{false};
static std::atomic<int> g_cdm_ok_ret{0};
static std::atomic<bool> g_cdm_hook_ready{false};
static std::once_flag g_cdm_hook_once;

struct CdmThreadSkipState {
    const uint8_t* mask = nullptr;
    int len = 0;
    int bar_idx = 0;
    int emitted = 0;
    int skipped = 0;
    bool active = false;
};

static thread_local CdmThreadSkipState tl_cdm_skip;

struct CdmExecSkipEntry {
    std::vector<uint8_t> mask;
    std::string tag;
    size_t num_nodes = 0;
    size_t first_non_kernel = 0;
    int first_non_kernel_type = -1;
    int planned_skips = 0;
    bool first_launch_done = false;
};

static thread_local CdmExecSkipEntry tl_cdm_pending;
static thread_local bool tl_cdm_has_pending = false;
static thread_local void* tl_cdm_launching_exec = nullptr;

struct CdmOverlapRegistry {
    std::mutex mtx;
    std::vector<std::pair<const void*, const void*>> disjoint_pairs;
    std::unordered_map<void*, std::vector<size_t>> marked_edges;
    std::unordered_map<void*, CdmExecSkipEntry> exec_map;
};

CdmOverlapRegistry& cdm_reg() noexcept {
    static CdmOverlapRegistry r;
    return r;
}

static int cdm_vfn148_hook(void* cmdbuf, void* info) {
    if (tl_cdm_skip.active) {
        int idx = tl_cdm_skip.bar_idx++;
        if (tl_cdm_skip.mask && idx < tl_cdm_skip.len && tl_cdm_skip.mask[idx] &&
            g_cdm_have_ok_ret.load(std::memory_order_acquire)) {
            tl_cdm_skip.skipped++;
            return g_cdm_ok_ret.load(std::memory_order_relaxed);
        }
        tl_cdm_skip.emitted++;
    }
    int rc = g_cdm_orig_vfn148(cmdbuf, info);
    if (!g_cdm_have_ok_ret.load(std::memory_order_relaxed)) {
        g_cdm_ok_ret.store(rc, std::memory_order_relaxed);
        g_cdm_have_ok_ret.store(true, std::memory_order_release);
    }
    return rc;
}

struct CdmPhdrProbe {
    bool found_lib = false;
    bool fingerprint_ok = false;
    int patched_slots = 0;
    uintptr_t base = 0;
};

static int cdm_phdr_cb(struct dl_phdr_info* info, size_t, void* data) {
    if (!info->dlpi_name || !std::strstr(info->dlpi_name, "libmusa." "so")) return 0;
    auto* probe = static_cast<CdmPhdrProbe*>(data);
    probe->found_lib = true;
    const uintptr_t base = static_cast<uintptr_t>(info->dlpi_addr);
    probe->base = base;
    void* const target = reinterpret_cast<void*>(base + kLibMusaVfn148TargetOff);
    // Verify target (base + 0x3410e0) appears in a non-executable PT_LOAD vtable slot (matches verified prototype).
    bool found_target_slot = false;
    for (int i = 0; i < info->dlpi_phnum && !found_target_slot; ++i) {
        if (info->dlpi_phdr[i].p_type != PT_LOAD) continue;
        if ((info->dlpi_phdr[i].p_flags & PF_X) != 0) continue;
        const uintptr_t seg_s = base + info->dlpi_phdr[i].p_vaddr;
        const uintptr_t seg_e = seg_s + info->dlpi_phdr[i].p_memsz;
        for (uintptr_t p = (seg_s + 7ULL) & ~7ULL; p + sizeof(void*) <= seg_e; p += sizeof(void*)) {
            if (*reinterpret_cast<void* const*>(p) == target) {
                found_target_slot = true;
                break;
            }
        }
    }
    if (!found_target_slot) return 1;

    probe->fingerprint_ok = true;
    g_cdm_orig_vfn148 = reinterpret_cast<CdmVfn148Fn>(target);

    const long pgsz = sysconf(_SC_PAGESIZE);
    if (pgsz <= 0) return 1;
    for (int i = 0; i < info->dlpi_phnum; ++i) {
        if (info->dlpi_phdr[i].p_type != PT_LOAD) continue;
        if ((info->dlpi_phdr[i].p_flags & PF_X) != 0) continue;
        const uintptr_t seg_s = base + info->dlpi_phdr[i].p_vaddr;
        const uintptr_t seg_e = seg_s + info->dlpi_phdr[i].p_memsz;
        for (uintptr_t p = (seg_s + 7ULL) & ~7ULL; p + sizeof(void*) <= seg_e; p += sizeof(void*)) {
            if (*reinterpret_cast<void* const*>(p) == target) {
                const uintptr_t page = p & ~static_cast<uintptr_t>(pgsz - 1);
                if (mprotect(reinterpret_cast<void*>(page), static_cast<size_t>(pgsz), PROT_READ | PROT_WRITE) == 0) {
                    *reinterpret_cast<void**>(p) = reinterpret_cast<void*>(&cdm_vfn148_hook);
                    probe->patched_slots++;
                }
            }
        }
    }
    return 1;
}

bool ensure_cdm_hook_ready() noexcept {
    if (!cdm_overlap_env_on()) return false;
    std::call_once(g_cdm_hook_once, []() {
        void* h = dlopen("libmusa.so.1", RTLD_LAZY | RTLD_NOLOAD);
        if (!h) h = dlopen("libmusa.so.1", RTLD_LAZY);
        (void)h;
        CdmPhdrProbe probe{};
        dl_iterate_phdr(cdm_phdr_cb, &probe);
        if (probe.fingerprint_ok && probe.patched_slots > 0) {
            g_cdm_hook_ready.store(true, std::memory_order_release);
            if (cdm_overlap_log_on()) {
                std::fprintf(stderr, "[cdm-overlap] hook ready: base=0x%lx patched=%d slots\n",
                             static_cast<unsigned long>(probe.base), probe.patched_slots);
            }
        } else {
            g_cdm_hook_ready.store(false, std::memory_order_release);
            std::fprintf(stderr,
                         "[cdm-overlap] fingerprint mismatch (found=%d fp_ok=%d patched=%d); fail-closed disabled\n",
                         probe.found_lib ? 1 : 0, probe.fingerprint_ok ? 1 : 0, probe.patched_slots);
        }
    });
    return g_cdm_hook_ready.load(std::memory_order_acquire);
}

#endif // defined(__MUSA_BUILD__)

} // namespace

bool musa_cdm_overlap_enabled() noexcept {
#if defined(__MUSA_BUILD__)
    return ensure_cdm_hook_ready();
#else
    return false;
#endif
}

void musa_cdm_overlap_register_disjoint_pair(const void* fn_prev, const void* fn_next) noexcept {
#if defined(__MUSA_BUILD__)
    if (!fn_prev || !fn_next) return;
    auto& r = cdm_reg();
    std::lock_guard<std::mutex> lk(r.mtx);
    for (const auto& kv : r.disjoint_pairs) {
        if (kv.first == fn_prev && kv.second == fn_next) return;
    }
    r.disjoint_pairs.emplace_back(fn_prev, fn_next);
#else
    (void)fn_prev;
    (void)fn_next;
#endif
}

void musa_cdm_overlap_mark_disjoint_next(void* stream) noexcept {
#if defined(__MUSA_BUILD__)
    if (!stream || !ensure_cdm_hook_ready()) return;
    musaStreamCaptureStatus st_cap = musaStreamCaptureStatusNone;
    unsigned long long cap_id = 0;
    musaGraph_t cap_graph = nullptr;
    const musaGraphNode_t* deps = nullptr;
    size_t num_deps = 0;
    if (musaStreamGetCaptureInfo_v2(static_cast<musaStream_t>(stream), &st_cap, &cap_id, &cap_graph,
                                    &deps, &num_deps) != musaSuccess ||
        st_cap != musaStreamCaptureStatusActive || !cap_graph) {
        return;
    }
    size_t n_nodes = 0;
    if (musaGraphGetNodes(cap_graph, nullptr, &n_nodes) != musaSuccess || n_nodes < 1) {
        return;
    }
    auto& r = cdm_reg();
    std::lock_guard<std::mutex> lk(r.mtx);
    r.marked_edges[static_cast<void*>(cap_graph)].push_back(n_nodes - 1);
#else
    (void)stream;
#endif
}

void musa_cdm_overlap_begin_instantiate(void* graph, const char* tag) noexcept {
#if defined(__MUSA_BUILD__)
    tl_cdm_skip = CdmThreadSkipState{};
    tl_cdm_has_pending = false;
    if (!graph || !ensure_cdm_hook_ready()) return;

    musaGraph_t g = static_cast<musaGraph_t>(graph);
    size_t num_nodes = 0;
    if (musaGraphGetNodes(g, nullptr, &num_nodes) != musaSuccess || num_nodes < 2) return;

    std::vector<musaGraphNode_t> nodes(num_nodes, nullptr);
    if (musaGraphGetNodes(g, &nodes[0], &num_nodes) != musaSuccess || num_nodes < 2) return;

    std::vector<musaGraphNodeType> types(num_nodes, musaGraphNodeTypeEmpty);
    std::vector<const void*> funcs(num_nodes, nullptr);
    size_t first_non_kernel = num_nodes;
    for (size_t i = 0; i < num_nodes; ++i) {
        if (musaGraphNodeGetType(nodes[i], &types[i]) != musaSuccess) {
            first_non_kernel = std::min(first_non_kernel, i);
            continue;
        }
        if (types[i] == musaGraphNodeTypeKernel) {
            musaKernelNodeParams kp{};
            if (musaGraphKernelNodeGetParams(nodes[i], &kp) == musaSuccess) {
                funcs[i] = kp.func;
            }
        } else {
            first_non_kernel = std::min(first_non_kernel, i);
        }
    }

    std::vector<uint8_t> mask(num_nodes - 1, 0);
    int planned = 0;
    {
        auto& r = cdm_reg();
        std::lock_guard<std::mutex> lk(r.mtx);

        // 1) Explicit capture-time marked disjoint edges (validated as consecutive kernels before any non-kernel).
        auto it_m = r.marked_edges.find(graph);
        if (it_m != r.marked_edges.end()) {
            for (size_t e : it_m->second) {
                if (e > 0 && e + 1 < first_non_kernel && types[e] == musaGraphNodeTypeKernel &&
                    types[e + 1] == musaGraphNodeTypeKernel) {
                    if (!mask[e]) {
                        mask[e] = 1;
                        planned++;
                    }
                }
            }
            r.marked_edges.erase(it_m);
        }

        // 2) Registered provably-disjoint adjacent kernel function pointer pairs.
        if (!r.disjoint_pairs.empty()) {
            const size_t limit = (first_non_kernel > 1) ? (first_non_kernel - 1) : 0;
            for (size_t i = 1; i < limit; ++i) {
                if (!funcs[i] || !funcs[i + 1] || mask[i]) continue;
                for (const auto& kv : r.disjoint_pairs) {
                    if (kv.first == funcs[i] && kv.second == funcs[i + 1]) {
                        mask[i] = 1;
                        planned++;
                        break;
                    }
                }
            }
        }
    }

    if (planned <= 0) return;

    tl_cdm_pending.mask = std::move(mask);
    tl_cdm_pending.tag = tag ? std::string(tag) : std::string("graph");
    tl_cdm_pending.num_nodes = num_nodes;
    tl_cdm_pending.first_non_kernel = first_non_kernel;
    tl_cdm_pending.first_non_kernel_type = (first_non_kernel < num_nodes) ? static_cast<int>(types[first_non_kernel]) : -1;
    tl_cdm_pending.planned_skips = planned;
    tl_cdm_pending.first_launch_done = false;
    tl_cdm_has_pending = true;

    tl_cdm_skip.mask = tl_cdm_pending.mask.data();
    tl_cdm_skip.len = static_cast<int>(tl_cdm_pending.mask.size());
    tl_cdm_skip.bar_idx = 0;
    tl_cdm_skip.emitted = 0;
    tl_cdm_skip.skipped = 0;
    tl_cdm_skip.active = true;
#else
    (void)graph;
    (void)tag;
#endif
}

void musa_cdm_overlap_end_instantiate(void* graph_exec) noexcept {
#if defined(__MUSA_BUILD__)
    const int inst_em = tl_cdm_skip.emitted;
    const int inst_sk = tl_cdm_skip.skipped;
    tl_cdm_skip = CdmThreadSkipState{};
    if (!tl_cdm_has_pending) return;
    tl_cdm_has_pending = false;
    if (!graph_exec) return;

    if (cdm_overlap_log_on() && (inst_em > 0 || inst_sk > 0)) {
        std::fprintf(stderr, "[cdm-overlap] instantiate tag=%s nodes=%zu fnk=%zu(t=%d) planned=%d em=%d sk=%d\n",
                     tl_cdm_pending.tag.c_str(), tl_cdm_pending.num_nodes,
                     tl_cdm_pending.first_non_kernel, tl_cdm_pending.first_non_kernel_type,
                     tl_cdm_pending.planned_skips, inst_em, inst_sk);
    }

    auto& r = cdm_reg();
    std::lock_guard<std::mutex> lk(r.mtx);
    r.exec_map[graph_exec] = std::move(tl_cdm_pending);
#else
    (void)graph_exec;
#endif
}

void musa_cdm_overlap_before_launch(void* graph_exec) noexcept {
#if defined(__MUSA_BUILD__)
    tl_cdm_launching_exec = nullptr;
    if (!graph_exec || !g_cdm_hook_ready.load(std::memory_order_relaxed)) return;
    auto& r = cdm_reg();
    std::lock_guard<std::mutex> lk(r.mtx);
    auto it = r.exec_map.find(graph_exec);
    if (it == r.exec_map.end() || it->second.first_launch_done) return;
    tl_cdm_skip.mask = &it->second.mask[0];
    tl_cdm_skip.len = static_cast<int>(it->second.mask.size());
    tl_cdm_skip.bar_idx = 0;
    tl_cdm_skip.emitted = 0;
    tl_cdm_skip.skipped = 0;
    tl_cdm_skip.active = true;
    tl_cdm_launching_exec = graph_exec;
#else
    (void)graph_exec;
#endif
}

void musa_cdm_overlap_after_launch(void* graph_exec) noexcept {
#if defined(__MUSA_BUILD__)
    if (!tl_cdm_launching_exec || tl_cdm_launching_exec != graph_exec) return;
    const int em = tl_cdm_skip.emitted;
    const int sk = tl_cdm_skip.skipped;
    tl_cdm_skip = CdmThreadSkipState{};
    tl_cdm_launching_exec = nullptr;

    std::string tag;
    size_t num_nodes = 0;
    int planned = 0;
    {
        auto& r = cdm_reg();
        std::lock_guard<std::mutex> lk(r.mtx);
        auto it = r.exec_map.find(graph_exec);
        if (it != r.exec_map.end()) {
            it->second.first_launch_done = true;
            tag = it->second.tag;
            num_nodes = it->second.num_nodes;
            planned = it->second.planned_skips;
        }
    }
    if (cdm_overlap_log_on()) {
        std::fprintf(stderr, "[cdm-overlap] first-launch tag=%s nodes=%zu planned=%d em=%d sk=%d\n",
                     tag.c_str(), num_nodes, planned, em, sk);
    }
#else
    (void)graph_exec;
#endif
}

void musa_cdm_overlap_destroy_exec(void* graph_exec) noexcept {
#if defined(__MUSA_BUILD__)
    if (!graph_exec || !g_cdm_hook_ready.load(std::memory_order_relaxed)) return;
    auto& r = cdm_reg();
    std::lock_guard<std::mutex> lk(r.mtx);
    r.exec_map.erase(graph_exec);
#else
    (void)graph_exec;
#endif
}


// === HERD_MUSA_GPU1_HN_COPY_KERNEL (BACKEND_SPLIT_DEFAULT, features/grouped-moe/src/musa_sym_pp.hip:3831) ===
bool musa_gpu1_hn_copy_kernel_enabled() noexcept {
    static const bool s_on = []() {
        const char* v = std::getenv("HERD_MUSA_GPU1_HN_COPY_KERNEL");
        return v && std::strcmp(v, "1") == 0;
    }();
    return s_on;
}

// === HERD_ROCM_SYM_TP2_AR_1CTA / HERD_MUSA_SYM_TP2_AR_1CTA / HERD_MUSA_SYM_TP2_AR_FAST_LD / HERD_ROCM_SYM_TP2_AR_FP16 / HERD_ROCM_SYM_TP2_AR_PERROW_MAX_ROWS / HERD_ROCM_SYM_TP2_LMHEAD_PERROW / HERD_ROCM_SYM_TP2_AR_ROWGROUP (MAKE_UNCONDITIONAL_VAL / MAKE_UNCONDITIONAL_ON / STRIP_LOSER_OFF, features/grouped-moe/src/musa_sym_tp2.hip:341) ===
// Tri-state 1-CTA mode: -1 = unset (HIP FP16 default rows<=4), 0 = explicit OFF (rows==1), 1 = explicit ON (rows<=8).
static inline int sym_tp2_ar_1cta_mode() noexcept {
    static const int mode = []() noexcept -> int {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        if (const char* rv = std::getenv("HERD_ROCM_SYM_TP2_AR_1CTA"); rv && rv[0] != '\0') {
            if (rv[0] == '1') return 1;
            if (rv[0] == '0') return 0;
        }
#endif
        if (const char* v = std::getenv("HERD_MUSA_SYM_TP2_AR_1CTA"); v && v[0] != '\0') {
            if (v[0] == '1') return 1;
            if (v[0] == '0') return 0;
        }
        return -1;
    }();
    return mode;
}

static inline bool sym_tp2_ar_force_1cta() noexcept {
    return sym_tp2_ar_1cta_mode() == 1;
}

static inline bool sym_tp2_ar_fast_ld() noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // RDNA2 Coherent-Host safety: always force volatile/coherent peer reads to prevent stale L0/L1 cache lines.
    return false;
#else
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_SYM_TP2_AR_FAST_LD");
        return v && v[0] == '1';
    }();
    return on;
#endif
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
static inline bool sym_tp2_rocm_ar_fp16_enabled() noexcept {
    static const bool on =
        sym_tp2_parse_rocm_ar_fp16_env_value(std::getenv("HERD_ROCM_SYM_TP2_AR_FP16"));
    return on;
}

// Wave R6/R9 RX 6800 (gfx1030) hardware A/B calibration (with 128-bit load_dwordx4 glc dlc):
//   rows <= 3 (<= 12 KiB, g1 / w2 / w3 MTP): 1-CTA saves ~0.50 ms/beat by cutting 160 graph nodes.
//   rows >= 4 (>= 16 KiB, b2 / b4 / b8): 16-CTA 128-bit parallel PCIe reads beat 1-CTA by 0.20..0.89 ms/beat.
static inline int sym_tp2_rocm_ar_fp16_1cta_max_rows() noexcept {
    const int ar_mode = sym_tp2_ar_1cta_mode();
    return (ar_mode == 1) ? 8 : (ar_mode == 0 ? 1 : 3);
}

// Wave R11-A: Fail-closed toggle for Per-Row Multi-CTA 1-Launch Fused FP16 AllReduce.
//   unset / ""  -> 16 (default: rows in [1..16] use 1-launch grid=rows x 256T, 0 local_tmp, 64B/row flags)
//   "0"         -> 0  (opt-out: falls back to legacy 1cta + 3-launch path)
//   "1".."16"   -> N  (explicit upper bound; no leading zeros, no trailing junk)
//   anything else -> stderr + std::abort()
static inline int sym_tp2_parse_rocm_ar_perrow_max_rows_env_value(const char* v) noexcept {
    if (!v || v[0] == '\0') return kSymTp2PerRowMaxRows;
    if (v[0] == '0' && v[1] == '\0') return 0;
    if (v[0] >= '1' && v[0] <= '9') {
        int val = 0;
        for (const char* p = v; *p != '\0'; ++p) {
            if (*p < '0' || *p > '9') {
                val = -1;
                break;
            }
            val = val * 10 + int(*p - '0');
            if (val > kSymTp2PerRowMaxRows) {
                val = -1;
                break;
            }
        }
        if (val >= 1 && val <= kSymTp2PerRowMaxRows) return val;
    }
    std::fprintf(stderr,
                 "[herd-sym-tp2] FATAL: invalid HERD_ROCM_SYM_TP2_AR_PERROW_MAX_ROWS='%s' "
                 "(expected unset, \"\", or integer in 0..%d without leading zeros)\n",
                 v, kSymTp2PerRowMaxRows);
    std::abort();
}

static inline int sym_tp2_rocm_ar_perrow_max_rows() noexcept {
    static const int max_rows =
        sym_tp2_parse_rocm_ar_perrow_max_rows_env_value(
            std::getenv("HERD_ROCM_SYM_TP2_AR_PERROW_MAX_ROWS"));
    return max_rows;
}

// Wave R12-A1: Fail-closed toggle for Per-Row Multi-CTA 1-Launch LM Head BAR2 Merge (grid=rows x 256T).
//   unset / "" / "1" -> true  (default: parallel per-row reduction + 64B cacheline per-row flags)
//   "0"              -> false (opt-out: legacy 1-CTA sequential row-loop merge kernel)
//   anything else    -> stderr + std::abort()
static inline bool sym_tp2_parse_rocm_lmhead_perrow_env_value(const char* v) noexcept {
    if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-sym-tp2] FATAL: invalid HERD_ROCM_SYM_TP2_LMHEAD_PERROW='%s' "
                 "(expected unset, \"\", \"1\", or \"0\")\n",
                 v);
    std::abort();
}

static inline bool sym_tp2_rocm_lmhead_perrow_enabled() noexcept {
    static const bool on =
        sym_tp2_parse_rocm_lmhead_perrow_env_value(
            std::getenv("HERD_ROCM_SYM_TP2_LMHEAD_PERROW"));
    return on;
}

// Wave R13-A3: Fail-closed toggle for Per-Row AR / MoE-Combine row-group batching (1, 2, or 4 rows/CTA).
//   unset / "" / "1" -> 1 (1 row/CTA, default per-row kernel)
//   "2"              -> 2 (2 rows/CTA, halves PCIe flag handshakes & CTAs)
//   "4"              -> 4 (4 rows/CTA, quarters PCIe flag handshakes & CTAs)
//   anything else    -> stderr + std::abort()
static inline int sym_tp2_parse_rocm_ar_rowgroup_env_value(const char* v) noexcept {
    if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return 1;
    if (v[0] == '2' && v[1] == '\0') return 2;
    if (v[0] == '4' && v[1] == '\0') return 4;
    std::fprintf(stderr,
                 "[herd-sym-tp2] FATAL: invalid HERD_ROCM_SYM_TP2_AR_ROWGROUP='%s' "
                 "(expected unset, \"\", \"1\", \"2\", or \"4\")\n",
                 v);
    std::abort();
}

static inline int sym_tp2_rocm_ar_rowgroup() noexcept {
    static const int rg =
        sym_tp2_parse_rocm_ar_rowgroup_env_value(
            std::getenv("HERD_ROCM_SYM_TP2_AR_ROWGROUP"));
    return rg;
}


// === HERD_ROCM_SYM_TP2_AR_ROWGROUP (STRIP_LOSER_OFF, features/grouped-moe/src/musa_sym_tp2.hip:1284) ===
// Wave R13-A3 (1C-FP16 RowGroup): Multi-Row-per-CTA (row_group in {1,2,4}) 1-Launch FP16 AllReduce.
//   - Cuts PCIe coherent flag handshakes by 2x (rg=2) or 4x (rg=4) with zero local-memory spill.
//   - Last-CTA compares atomicAdd(local_done_cnt, 1u) == gridDim.x - 1u (100% Graph replayable).
__global__ void __launch_bounds__(256, 4)
sym_tp2_allreduce_rowgroup_perrow_fp16_kernel(float* __restrict__ buf,
                                              float* __restrict__ peer_inbox0,
                                              float* __restrict__ peer_inbox1,
                                              const float* __restrict__ local_inbox0,
                                              const float* __restrict__ local_inbox1,
                                              volatile uint32_t* peer_flag0,
                                              volatile uint32_t* peer_flag1,
                                              volatile uint32_t* local_flag0,
                                              volatile uint32_t* local_flag1,
                                              uint32_t* __restrict__ local_seq,
                                              uint32_t* __restrict__ local_done_cnt,
                                              int n_vec8, int rows, int row_group) {
    const int grp = int(blockIdx.x);
    const int row0 = grp * row_group;
    if (row0 >= rows) return;
    const int tid = int(threadIdx.x);
    const int rc = (row0 + row_group <= rows) ? row_group : (rows - row0);
    const uint32_t n_ctas = uint32_t(gridDim.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_peer = reinterpret_cast<uint4*>(slot ? peer_inbox1 : peer_inbox0);
    const uint4* __restrict__ src_local = reinterpret_cast<const uint4*>(slot ? local_inbox1 : local_inbox0);
    float4* __restrict__ io = reinterpret_cast<float4*>(buf);

    if (tid < n_vec8) {
        for (int dr = 0; dr < rc; ++dr) {
            const size_t idx8 = size_t(row0 + dr) * size_t(n_vec8) + size_t(tid);
            const float4 a0 = io[idx8 * 2u];
            const float4 a1 = io[idx8 * 2u + 1u];
            dst_peer[idx8] = sym_tp2_pack_f4x2_to_h8(a0, a1);
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(grp) * size_t(kSymTp2PerRowFlagStride);
        volatile uint32_t* pf = (slot ? peer_flag1 : peer_flag0) + f_off;
        volatile uint32_t* lf = (slot ? local_flag1 : local_flag0) + f_off;
        sym_tp2_store_flag_rel(pf, seq);
        sym_tp2_wait_flag_backoff(lf, seq);
    }
    __syncthreads();

    if (tid < n_vec8) {
        for (int dr = 0; dr < rc; ++dr) {
            const size_t idx8 = size_t(row0 + dr) * size_t(n_vec8) + size_t(tid);
            const float4 a0 = io[idx8 * 2u];
            const float4 a1 = io[idx8 * 2u + 1u];
            float4 b0, b1;
            sym_tp2_unpack_h8_to_f4x2(sym_tp2_ld_vol_u4(src_local + idx8), b0, b1);
            io[idx8 * 2u]      = make_float4(a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w);
            io[idx8 * 2u + 1u] = make_float4(a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, a1.w + b1.w);
        }
    }
    __syncthreads();
    if (tid == 0) {
        if (n_ctas == 1u) {
            *local_seq = seq;
        } else if (atomicAdd(local_done_cnt, 1u) == n_ctas - 1u) {
            *local_done_cnt = 0u;
            *local_seq = seq;
        }
    }
}

// === HERD_ROCM_SYM_TP2_AR_ROWGROUP (STRIP_LOSER_OFF, features/grouped-moe/src/musa_sym_tp2.hip:1417) ===
// Wave R13-A3 (2B-FP16 RowGroup): Multi-Row-per-CTA (row_group in {1,2,4}) MoE Combine + FP16 AR + GR Write.
//   - Cuts PCIe flag handshakes by 2x/4x while keeping 0 B LDS, 0 spill, and VGPR <= 48.
__global__ void __launch_bounds__(256, 4)
sym_tp2_moe_combine_ar_gr_write_rowgroup_perrow_fp16_kernel(float* __restrict__ r_io,
                                                            const float* __restrict__ fo_partial,
                                                            const float* __restrict__ sg,
                                                            const float* __restrict__ d_buf,
                                                            const float* __restrict__ wts,
                                                            const int32_t* __restrict__ ids,
                                                            const float* __restrict__ inject,
                                                            float* __restrict__ tap_out,
                                                            int64_t tap_stride,
                                                            float* __restrict__ peer_inbox0,
                                                            float* __restrict__ peer_inbox1,
                                                            const float* __restrict__ local_inbox0,
                                                            const float* __restrict__ local_inbox1,
                                                            volatile uint32_t* peer_flag0,
                                                            volatile uint32_t* peer_flag1,
                                                            volatile uint32_t* local_flag0,
                                                            volatile uint32_t* local_flag1,
                                                            uint32_t* __restrict__ local_seq,
                                                            uint32_t* __restrict__ local_done_cnt,
                                                            int n_embd, int n_used, int hc, int rows,
                                                            int row_group) {
    const int grp = int(blockIdx.x);
    const int row0 = grp * row_group;
    if (row0 >= rows) return;
    const int tid = int(threadIdx.x);
    const int rc = (row0 + row_group <= rows) ? row_group : (rows - row0);
    const int n_vec4 = n_embd >> 2;
    const int n_vec8 = n_embd >> 3;
    const uint32_t n_ctas = uint32_t(gridDim.x);
    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* __restrict__ dst_peer = reinterpret_cast<uint4*>(slot ? peer_inbox1 : peer_inbox0);
    const uint4* __restrict__ src_local = reinterpret_cast<const uint4*>(slot ? local_inbox1 : local_inbox0);
    const float4* __restrict__ fo4 = reinterpret_cast<const float4*>(fo_partial);
    const float4* __restrict__ d4 = reinterpret_cast<const float4*>(d_buf);

    auto combine_row = [&](int row, float4& o0, float4& o1) {
        const float gate = 1.0f / (1.0f + __expf(-sg[row]));
        const size_t row_off4 = size_t(row) * size_t(n_vec4);
        const size_t j4_0 = size_t(tid) * 2u;
        const size_t j4_1 = j4_0 + 1u;
        const float4 fp0 = fo4[row_off4 + j4_0];
        const float4 fp1 = fo4[row_off4 + j4_1];
        float a0x = fp0.x * gate, a0y = fp0.y * gate, a0z = fp0.z * gate, a0w = fp0.w * gate;
        float a1x = fp1.x * gate, a1y = fp1.y * gate, a1z = fp1.z * gate, a1w = fp1.w * gate;
        const int32_t* row_ids = ids + size_t(row) * size_t(n_used);
        const float* row_wts = wts + size_t(row) * size_t(n_used);
        for (int k = 0; k < n_used; ++k) {
            const int eid = row_ids[k];
            if (eid >= 0) {
                const float w = row_wts[k];
                const size_t base4 = size_t(row * n_used + k) * size_t(n_vec4);
                const float4 dv0 = d4[base4 + j4_0];
                const float4 dv1 = d4[base4 + j4_1];
                a0x = fmaf(w, dv0.x, a0x); a0y = fmaf(w, dv0.y, a0y);
                a0z = fmaf(w, dv0.z, a0z); a0w = fmaf(w, dv0.w, a0w);
                a1x = fmaf(w, dv1.x, a1x); a1y = fmaf(w, dv1.y, a1y);
                a1z = fmaf(w, dv1.z, a1z); a1w = fmaf(w, dv1.w, a1w);
            }
        }
        o0 = make_float4(a0x, a0y, a0z, a0w);
        o1 = make_float4(a1x, a1y, a1z, a1w);
    };

    // Stream rows without cross-barrier register arrays so VGPR stays <= 48, 0 B LDS, 0 spill.
    if (tid < n_vec8) {
        for (int dr = 0; dr < rc; ++dr) {
            const int row = row0 + dr;
            float4 cur0, cur1;
            combine_row(row, cur0, cur1);
            dst_peer[size_t(row) * size_t(n_vec8) + size_t(tid)] = sym_tp2_pack_f4x2_to_h8(cur0, cur1);
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const size_t f_off = size_t(grp) * size_t(kSymTp2PerRowFlagStride);
        volatile uint32_t* pf = (slot ? peer_flag1 : peer_flag0) + f_off;
        volatile uint32_t* lf = (slot ? local_flag1 : local_flag0) + f_off;
        sym_tp2_store_flag_rel(pf, seq);
        sym_tp2_wait_flag_backoff(lf, seq);
    }
    __syncthreads();

    if (tid < n_vec8) {
        const float inv_hc = 1.0f / float(hc);
        const size_t j4_0 = size_t(tid) * 2u;
        const size_t j4_1 = j4_0 + 1u;
        for (int dr = 0; dr < rc; ++dr) {
            const int row = row0 + dr;
            float4 cur0, cur1;
            combine_row(row, cur0, cur1);

            float4 b0, b1;
            sym_tp2_unpack_h8_to_f4x2(
                sym_tp2_ld_vol_u4(src_local + size_t(row) * size_t(n_vec8) + size_t(tid)), b0, b1);
            const float4 tot0 = make_float4(cur0.x + b0.x, cur0.y + b0.y, cur0.z + b0.z, cur0.w + b0.w);
            const float4 tot1 = make_float4(cur1.x + b1.x, cur1.y + b1.y, cur1.z + b1.z, cur1.w + b1.w);

            const float* inj = inject + size_t(row) * size_t(hc);
            float4* __restrict__ r_row4 =
                reinterpret_cast<float4*>(r_io + size_t(row) * size_t(hc) * size_t(n_embd));
            float m0x = 0.0f, m0y = 0.0f, m0z = 0.0f, m0w = 0.0f;
            float m1x = 0.0f, m1y = 0.0f, m1z = 0.0f, m1w = 0.0f;
            for (int h = 0; h < hc; ++h) {
                const float g = 2.0f / (1.0f + __expf(-inj[h] * inv_hc));
                float4* rp0 = r_row4 + size_t(h) * size_t(n_vec4) + j4_0;
                float4* rp1 = r_row4 + size_t(h) * size_t(n_vec4) + j4_1;
                const float4 c0 = *rp0;
                const float4 c1 = *rp1;
                const float4 nv0 = make_float4(fmaf(tot0.x, g, c0.x), fmaf(tot0.y, g, c0.y),
                                               fmaf(tot0.z, g, c0.z), fmaf(tot0.w, g, c0.w));
                const float4 nv1 = make_float4(fmaf(tot1.x, g, c1.x), fmaf(tot1.y, g, c1.y),
                                               fmaf(tot1.z, g, c1.z), fmaf(tot1.w, g, c1.w));
                *rp0 = nv0;
                *rp1 = nv1;
                m0x += nv0.x; m0y += nv0.y; m0z += nv0.z; m0w += nv0.w;
                m1x += nv1.x; m1y += nv1.y; m1z += nv1.z; m1w += nv1.w;
            }
            if (tap_out) {
                float* dst0 = tap_out + size_t(row) * size_t(tap_stride) + size_t(tid) * 8u;
                if ((reinterpret_cast<uintptr_t>(dst0) & 15u) == 0u) {
                    reinterpret_cast<float4*>(dst0)[0] = make_float4(m0x * inv_hc, m0y * inv_hc, m0z * inv_hc, m0w * inv_hc);
                    reinterpret_cast<float4*>(dst0)[1] = make_float4(m1x * inv_hc, m1y * inv_hc, m1z * inv_hc, m1w * inv_hc);
                } else {
                    dst0[0] = m0x * inv_hc; dst0[1] = m0y * inv_hc; dst0[2] = m0z * inv_hc; dst0[3] = m0w * inv_hc;
                    dst0[4] = m1x * inv_hc; dst0[5] = m1y * inv_hc; dst0[6] = m1z * inv_hc; dst0[7] = m1w * inv_hc;
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        if (n_ctas == 1u) {
            *local_seq = seq;
        } else if (atomicAdd(local_done_cnt, 1u) == n_ctas - 1u) {
            *local_done_cnt = 0u;
            *local_seq = seq;
        }
    }
}

// === HERD_MUSA_SYM_TP2_AR_FAST_LD (STRIP_LOSER_OFF, features/grouped-moe/src/musa_sym_tp2.hip:2178) ===
        if (fast_ld) {
            sym_tp2_ar_add_vec4_kernel<true><<<grid, bdim, 0, st>>>(
                ptr, rt.ar_inbox[rank][0], rt.ar_inbox[rank][1], rt.ar_seq[rank], n_vec4);
        } else {
            sym_tp2_ar_add_vec4_kernel<false><<<grid, bdim, 0, st>>>(
                ptr, rt.ar_inbox[rank][0], rt.ar_inbox[rank][1], rt.ar_seq[rank], n_vec4);
        }

// === HERD_MUSA_SYM_TP2_AR_FAST_LD (STRIP_LOSER_OFF, features/grouped-moe/src/musa_sym_tp2.hip:2260) ===
        if (sym_tp2_ar_fast_ld()) {
            sym_tp2_ar_gr_write_vec4_kernel<true><<<g, 128u, 0, st>>>(
                r_io, inject, tap_out, tap_stride,
                rt.ar_local[rank][0], rt.ar_local[rank][1],
                rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                rt.ar_seq[rank], n_embd, hc, rows);
        } else {
            sym_tp2_ar_gr_write_vec4_kernel<false><<<g, 128u, 0, st>>>(
                r_io, inject, tap_out, tap_stride,
                rt.ar_local[rank][0], rt.ar_local[rank][1],
                rt.ar_inbox[rank][0], rt.ar_inbox[rank][1],
                rt.ar_seq[rank], n_embd, hc, rows);
        }

// === HERD_ROCM_SYM_TP3_PINGPONG / HERD_ROCM_SYM_TP3_PF_MAXROWS (MAKE_UNCONDITIONAL_ON / MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/musa_sym_tp3.hpp:26) ===
// Fail-closed ROCm Sym-TP3 environment parsers:
//   HERD_ROCM_SYM_TP3: unset / "" / "0" -> false (default OFF); "1" -> true; else stderr + std::abort().
inline bool sym_tp3_parse_rocm_env_value(const char* v) noexcept {
    if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::fprintf(stderr,
                 "[herd-sym-tp3] FATAL: invalid HERD_ROCM_SYM_TP3='%s' "
                 "(expected unset, \"\", \"0\", or \"1\")\n",
                 v);
    std::abort();
}

// Fail-closed BAR2 P2P direct-VRAM mutual-push toggle:
//   HERD_ROCM_SYM_TP3_P2P: unset / "" / "0" -> false (default OFF); "1" -> true; else stderr + std::abort().
inline bool sym_tp3_parse_rocm_p2p_env_value(const char* v) noexcept {
    if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::fprintf(stderr,
                 "[herd-sym-tp3] FATAL: invalid HERD_ROCM_SYM_TP3_P2P='%s' "
                 "(expected unset, \"\", \"0\", or \"1\")\n",
                 v);
    std::abort();
}

// Fail-closed 2-Bank Split-Phase Ping-Pong toggle:
//   HERD_ROCM_SYM_TP3_PINGPONG: unset / "" / "1" -> true (default ON when TP3 is active); "0" -> false; else abort.
inline bool sym_tp3_parse_rocm_pingpong_env_value(const char* v) noexcept {
    if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-sym-tp3] FATAL: invalid HERD_ROCM_SYM_TP3_PINGPONG='%s' "
                 "(expected unset, \"\", \"1\", or \"0\")\n",
                 v);
    std::abort();
}

// Fail-closed prefill chunk max rows parser:
//   HERD_ROCM_SYM_TP3_PF_MAXROWS: unset / "" / "1024" -> 1024 (default); "512" -> 512; else stderr + std::abort().
inline int sym_tp3_parse_rocm_pf_max_rows_env_value(const char* v) noexcept {
    if (!v || v[0] == '\0') return kSymTp3PrefillMaxRows;
    if (v[0] == '5' && v[1] == '1' && v[2] == '2' && v[3] == '\0') return 512;
    if (v[0] == '1' && v[1] == '0' && v[2] == '2' && v[3] == '4' && v[4] == '\0') return 1024;
    std::fprintf(stderr,
                 "[herd-sym-tp3] FATAL: invalid HERD_ROCM_SYM_TP3_PF_MAXROWS='%s' "
                 "(expected unset, \"\", \"512\", or \"1024\")\n",
                 v);
    std::abort();
}

inline int sym_tp3_prefill_max_rows() noexcept {
    static const int kMaxRows = sym_tp3_parse_rocm_pf_max_rows_env_value(
        std::getenv("HERD_ROCM_SYM_TP3_PF_MAXROWS"));
    return kMaxRows;
}

// === HERD_ROCM_TP3_QSA_SWAP_12 / HERD_ROCM_TP3_SHARED_BAL (STRIP_LOSER_OFF, features/grouped-moe/src/musa_sym_tp3.hpp:91) ===
inline bool sym_tp3_qsa_swap_12_enabled() noexcept {
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    const char* v = std::getenv("HERD_ROCM_TP3_QSA_SWAP_12");
    if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) {
        cached = 0;
    } else if (v[0] == '1' && v[1] == '\0') {
        cached = 1;
    } else {
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_TP3_QSA_SWAP_12=\"%s\" (expected 0/1)\n", v);
        std::abort();
    }
    return cached != 0;
}

inline int sym_tp3_shared_bal_mode() noexcept {
    static int cached = -1;
    if (cached >= 0) return cached;
    const char* v = std::getenv("HERD_ROCM_TP3_SHARED_BAL");
    if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) {
        cached = 0;
    } else if (v[0] == '1' && v[1] == '\0') {
        cached = 1;
    } else if (v[0] == '2' && v[1] == '\0') {
        cached = 2;
    } else if (v[0] == 51 && v[1] == 0) {
        cached = 3;
    } else {
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_TP3_SHARED_BAL=\"%s\" (expected 0/1/2/3)\n", v);
        std::abort();
    }
    return cached;
}

inline bool sym_tp3_shared_bal_enabled() noexcept {
    return sym_tp3_shared_bal_mode() != 0;
}

inline SymTp3Geometry sym_tp3_geometry_for_rank(int rank) noexcept {
    const int sh_bal_mode = sym_tp3_shared_bal_mode();
    const bool qsa_swap_12 = sym_tp3_qsa_swap_12_enabled();
    SymTp3Geometry g{};
    if (rank == 0) {
        g.rank = 0;
        g.valid = true;
        g.gdn_k_heads = 5;
        g.gdn_v_heads = 10;
        g.gdn_k_head_off = 0;
        g.gdn_d_inner = 1280;
        g.gdn_conv_dim = 2560;
        g.qsa_n_head = 6;
        g.qsa_n_kv = 1;
        g.qsa_q_head_off = 0;
        g.qsa_kv_head_off = 0;
        g.qsa_wo_n_in = 1536;
        g.sh_ff = 256;
        g.sh_off = 0;
        g.run_shared = (sh_bal_mode != 1);
        g.expert_rem = 1;
        g.router_parity_code = (kSymTp3World << 4) | g.expert_rem;
    } else if (rank == 1) {
        g.rank = 1;
        g.valid = true;
        g.gdn_k_heads = 5;
        g.gdn_v_heads = 10;
        g.gdn_k_head_off = 5;
        g.gdn_d_inner = 1280;
        g.gdn_conv_dim = 2560;
        if (qsa_swap_12) {
            g.qsa_n_head = 6;
            g.qsa_n_kv = 1;
            g.qsa_q_head_off = 10;
            g.qsa_kv_head_off = 1;
            g.qsa_wo_n_in = 1536;
        } else {
            g.qsa_n_head = 4;
            g.qsa_n_kv = 2;
            g.qsa_q_head_off = 6;
            g.qsa_kv_head_off = 0;
            g.qsa_wo_n_in = 1024;
        }
        g.sh_ff = 256;
        g.sh_off = (sh_bal_mode == 0 || sh_bal_mode == 3) ? 256 : 0;
        g.run_shared = (sh_bal_mode == 0 || sh_bal_mode == 3);
        g.expert_rem = 2;
        g.router_parity_code = (kSymTp3World << 4) | g.expert_rem;
    } else if (rank == 2) {
        g.rank = 2;
        g.valid = true;
        g.gdn_k_heads = 6;
        g.gdn_v_heads = 12;
        g.gdn_k_head_off = 10;
        g.gdn_d_inner = 1536;
        g.gdn_conv_dim = 3072;
        if (qsa_swap_12) {
            g.qsa_n_head = 4;
            g.qsa_n_kv = 2;
            g.qsa_q_head_off = 6;
            g.qsa_kv_head_off = 0;
            g.qsa_wo_n_in = 1024;
        } else {
            g.qsa_n_head = 6;
            g.qsa_n_kv = 1;
            g.qsa_q_head_off = 10;
            g.qsa_kv_head_off = 1;
            g.qsa_wo_n_in = 1536;
        }
        g.sh_ff = (sh_bal_mode == 1) ? 512 : 256;
        g.sh_off = (sh_bal_mode == 2) ? 256 : 0;
        g.run_shared = (sh_bal_mode == 1 || sh_bal_mode == 2);
        g.expert_rem = 0;
        g.router_parity_code = (kSymTp3World << 4) | g.expert_rem;
    }
    return g;
}

// === HERD_ROCM_TP3_AR_FP32_CAUSAL / HERD_ROCM_SYM_TP3_PREFILL_CTAS / HERD_ROCM_SYM_TP3_AR_GR_NORM_BATCH4_RMS / HERD_ROCM_GDN_PF_NORM_OUT_SYNC_OPT / HERD_ROCM_SYM_TP3_MOE_PRESUM_FULLCU / HERD_ROCM_SYM_TP3_AR_RING_STAGGER (STRIP_LOSER_OFF / MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/musa_sym_tp3.hip:38) ===
static bool sym_tp3_ar_fp32_causal_enabled() noexcept {
    static const bool kOn = ::herd::parse_strict_01_getenv("herd-rocm", "HERD_ROCM_TP3_AR_FP32_CAUSAL", false);
    return kOn;
}
static inline size_t sym_tp3_prefill_slot_u32() noexcept {
    const size_t per_row = sym_tp3_ar_fp32_causal_enabled() ? 2048u : 1024u;
    return size_t(sym_tp3_prefill_max_rows()) * per_row; // 8192 B/row for FP32 causal, 4096 B/row for FP16
}
constexpr int kSymTp3PrefillMaxCtas = 64;
constexpr size_t kSymTp3FlagElemsPerSlot = size_t(kSymTp3MaxRows) * size_t(kSymTp3FlagStride);
constexpr size_t kSymTp3PrefillFlagElemsPerSlot = size_t(kSymTp3PrefillMaxCtas) * size_t(kSymTp3FlagStride);

static int sym_tp3_prefill_ctas() noexcept {
    static const int kCtas = []() {
        const char* v = std::getenv("HERD_ROCM_SYM_TP3_PREFILL_CTAS");
        if (!v || v[0] == '\0') return 16;
        char* end = nullptr;
        long n = std::strtol(v, &end, 10);
        if (end && *end == '\0' && (n == 4 || n == 8 || n == 16 || n == 32 || n == 48 || n == 60 || n == 64)) {
            return static_cast<int>(n);
        }
        std::fprintf(stderr, "[herd-rocm] FATAL: invalid HERD_ROCM_SYM_TP3_PREFILL_CTAS=%s (expected 4, 8, 16, 32, 48, 60, or 64)\n", v);
        std::fflush(stderr);
        std::abort();
    }();
    return kCtas;
}

static bool sym_tp3_parse_toggle_01_env(const char* name, const char* v, bool default_on = false) noexcept {
    return ::herd::parse_strict_01_env("herd-rocm", name, v, default_on);
}

static bool sym_tp3_ar_gr_norm_batch4_rms_enabled() noexcept {
    static const bool kOn = sym_tp3_parse_toggle_01_env(
        "HERD_ROCM_SYM_TP3_AR_GR_NORM_BATCH4_RMS", std::getenv("HERD_ROCM_SYM_TP3_AR_GR_NORM_BATCH4_RMS"));
    return kOn;
}

static bool gdn_pf_norm_out_sync_opt_enabled() noexcept {
    static const bool kOn = sym_tp3_parse_toggle_01_env(
        "HERD_ROCM_GDN_PF_NORM_OUT_SYNC_OPT", std::getenv("HERD_ROCM_GDN_PF_NORM_OUT_SYNC_OPT"));
    return kOn;
}

static bool sym_tp3_moe_presum_fullcu_enabled() noexcept {
    static const bool kOn = sym_tp3_parse_toggle_01_env(
        "HERD_ROCM_SYM_TP3_MOE_PRESUM_FULLCU", std::getenv("HERD_ROCM_SYM_TP3_MOE_PRESUM_FULLCU"));
    return kOn;
}

static bool sym_tp3_ar_ring_stagger_enabled() noexcept {
    static const bool kOn = sym_tp3_parse_toggle_01_env(
        "HERD_ROCM_SYM_TP3_AR_RING_STAGGER", std::getenv("HERD_ROCM_SYM_TP3_AR_RING_STAGGER"));
    return kOn;
}

// === HERD_ROCM_SYM_TP3_AR_NOFENCE / HERD_ROCM_SYM_TP3_AR_REG_LOCAL (STRIP_LOSER_OFF, features/grouped-moe/src/musa_sym_tp3.hip:900) ===
static bool sym_tp3_ar_nofence_enabled() noexcept {
    static const bool kOn = ::herd::parse_strict_01_getenv("herd-rocm", "HERD_ROCM_SYM_TP3_AR_NOFENCE", false);
    return kOn;
}

static int sym_tp3_ar_reg_local_cap() noexcept {
    static const int kCap = []() {
        const char* v = std::getenv("HERD_ROCM_SYM_TP3_AR_REG_LOCAL");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return 0;
        if (v[0] == '1' && v[1] == '\0') return 8;
        if (v[0] == '4' && v[1] == '\0') return 4;
        if (v[0] == '8' && v[1] == '\0') return 8;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_SYM_TP3_AR_REG_LOCAL='%s' (expected 0, 1, 4, or 8)\n", v);
        std::abort();
    }();
    return kCap;
}


// === HERD_ROCM_SYM_TP3_GR_NORM_NO_LOCAL (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/musa_sym_tp3.hip:1093) ===
// Prefill gr_norm NO_LOCAL toggle (default ON, fail-closed): skip loc_my write/read and re-pack bo4 in loop2.
static bool sym_tp3_gr_norm_no_local_enabled() noexcept {
    static const bool kOn = ::herd::parse_strict_01_getenv("herd-rocm", "HERD_ROCM_SYM_TP3_GR_NORM_NO_LOCAL", true);
    return kOn;
}


// === HERD_ROCM_TP3_PF_TIKTOK (STRIP_LOSER_OFF, features/grouped-moe/src/musa_sym_tp3.hip:2313) ===
// Prefill Bulk Tik-Tok toggle (default OFF, fail-closed).
static bool sym_tp3_pf_tiktok_enabled() noexcept {
    static const bool kOn = ::herd::parse_strict_01_getenv("herd-rocm", "HERD_ROCM_TP3_PF_TIKTOK", false);
    return kOn;
}


// === HERD_ROCM_SYM_TP3_PINGPONG (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/musa_sym_tp3.hip:3290) ===
bool sym_tp3_enabled_by_env() noexcept {
    static const bool on = sym_tp3_parse_rocm_env_value(std::getenv("HERD_ROCM_SYM_TP3"));
    return on;
}

bool sym_tp3_pingpong_enabled_by_env() noexcept {
    static const bool on = sym_tp3_parse_rocm_pingpong_env_value(std::getenv("HERD_ROCM_SYM_TP3_PINGPONG"));
    return on;
}

bool sym_tp3_is_ready() noexcept {
    return tp3_rt().ready.load(std::memory_order_acquire);
}

bool sym_tp3_p2p_enabled_by_env() noexcept {
    static const bool kOn = sym_tp3_parse_rocm_p2p_env_value(std::getenv("HERD_ROCM_SYM_TP3_P2P"));
    return kOn;
}

// === HERD_ROCM_SYM_TP3_AR_REG_LOCAL / HERD_ROCM_SYM_TP3_AR_RING_STAGGER (STRIP_LOSER_OFF, features/grouped-moe/src/musa_sym_tp3.hip:3684) ===
template <bool FUSE_MOE, bool NOFENCE, typename... Args>
static inline void launch_sym_tp3_bulk_fp16(int pf_ctas, hipStream_t st, Args... args) {
    const int cap = sym_tp3_ar_reg_local_cap();
    const bool rs = sym_tp3_ar_ring_stagger_enabled();
    if (rs) {
        if (cap == 4) {
            sym_tp3_allreduce_bulk_fp16_kernel<FUSE_MOE, NOFENCE, 4, true><<<pf_ctas, 256u, 0, st>>>(args...);
        } else if (cap == 8) {
            sym_tp3_allreduce_bulk_fp16_kernel<FUSE_MOE, NOFENCE, 8, true><<<pf_ctas, 256u, 0, st>>>(args...);
        } else {
            sym_tp3_allreduce_bulk_fp16_kernel<FUSE_MOE, NOFENCE, 0, true><<<pf_ctas, 256u, 0, st>>>(args...);
        }
    } else {
        if (cap == 4) {
            sym_tp3_allreduce_bulk_fp16_kernel<FUSE_MOE, NOFENCE, 4, false><<<pf_ctas, 256u, 0, st>>>(args...);
        } else if (cap == 8) {
            sym_tp3_allreduce_bulk_fp16_kernel<FUSE_MOE, NOFENCE, 8, false><<<pf_ctas, 256u, 0, st>>>(args...);
        } else {
            sym_tp3_allreduce_bulk_fp16_kernel<FUSE_MOE, NOFENCE, 0, false><<<pf_ctas, 256u, 0, st>>>(args...);
        }
    }
}

// === HERD_ROCM_SYM_TP3_GR_NORM_QUANT_XN / HERD_ROCM_SYM_TP3_PF_AR_GR_NORM / HERD_ROCM_SYM_TP3_GR_NORM_NO_LOCAL / HERD_ROCM_SYM_TP3_AR_NOFENCE / HERD_ROCM_SYM_TP3_AR_RING_STAGGER / HERD_ROCM_TP3_AR_FP32_CAUSAL / HERD_ROCM_SYM_TP3_AR_GR_NORM_BATCH4_RMS (MAKE_UNCONDITIONAL_ON / STRIP_LOSER_OFF, features/grouped-moe/src/musa_sym_tp3.hip:3844) ===
bool sym_tp3_gr_norm_quant_xn_enabled() noexcept {
    static const bool kOn = ::herd::parse_strict_01_getenv("herd-rocm", "HERD_ROCM_SYM_TP3_GR_NORM_QUANT_XN", true);
    return kOn;
}

bool sym_tp3_pf_ar_gr_norm_enabled() noexcept {
    static const bool kOn = sym_tp3_parse_toggle_01_env(
        "HERD_ROCM_SYM_TP3_PF_AR_GR_NORM", std::getenv("HERD_ROCM_SYM_TP3_PF_AR_GR_NORM"), true);
    return kOn;
}

bool sym_tp3_allreduce_bulk_fp16_gr_norm(int rank,
                                         float* r_io,
                                         const float* block_out,
                                         const float* prev_inject,
                                         const float* w_norm,
                                         float* gr_xn,
                                         int rows, int dim, int hc,
                                         float eps, void* stream,
                                         uint32_t* x_u32_out,
                                         float* x_scales,
                                         uint32_t* x_sums) noexcept {
    SymTp3Runtime& rt = tp3_rt();
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World) return false;
    if (sym_tp3_pf_tiktok_enabled()) return false;
    const int pf_max_rows = sym_tp3_prefill_max_rows();
    if (!r_io || !block_out || !prev_inject || !w_norm || !gr_xn || !stream) return false;
    if (rows < 1 || rows > pf_max_rows || dim != kSymTp3MaxDim || hc != 4) return false;
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(block_out) |
          reinterpret_cast<uintptr_t>(w_norm) | reinterpret_cast<uintptr_t>(gr_xn)) & 15u) != 0u) return false;
    const bool want_qxn = (x_u32_out != nullptr && x_scales != nullptr && x_sums != nullptr);
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    const unsigned pf_ctas = static_cast<unsigned>(sym_tp3_prefill_ctas());
    hipStream_t st = static_cast<hipStream_t>(stream);
    const bool no_local = sym_tp3_gr_norm_no_local_enabled();
    const bool nofence = sym_tp3_ar_nofence_enabled();
    const bool ring_stagger = sym_tp3_ar_ring_stagger_enabled();
    if (rt.p2p_active) {
        auto call_p2p = [&](auto nf_tag, auto nl_tag, auto qx_tag) {
            constexpr bool NF = decltype(nf_tag)::value;
            constexpr bool NL = decltype(nl_tag)::value;
            constexpr bool QX = decltype(qx_tag)::value;
            sym_tp3_allreduce_bulk_fp16_gr_norm_p2p_kernel<NF, NL, QX><<<pf_ctas, 256u, 0, st>>>(
                rank, r_io, block_out, prev_inject, w_norm, gr_xn,
                rt.prefill_local_d[rank],
                rt.p2p_prefill_buf_d[pa][rank][0], rt.p2p_prefill_buf_d[pa][rank][1],
                rt.p2p_prefill_buf_d[pb][rank][0], rt.p2p_prefill_buf_d[pb][rank][1],
                rt.p2p_prefill_buf_d[rank][pa][0], rt.p2p_prefill_buf_d[rank][pa][1],
                rt.p2p_prefill_buf_d[rank][pb][0], rt.p2p_prefill_buf_d[rank][pb][1],
                rt.p2p_prefill_flag_d[pa][rank][0], rt.p2p_prefill_flag_d[pa][rank][1],
                rt.p2p_prefill_flag_d[pb][rank][0], rt.p2p_prefill_flag_d[pb][rank][1],
                rt.p2p_prefill_flag_d[rank][pa][0], rt.p2p_prefill_flag_d[rank][pa][1],
                rt.p2p_prefill_flag_d[rank][pb][0], rt.p2p_prefill_flag_d[rank][pb][1],
                rt.p2p_prefill_ack_d[rank][pa][0], rt.p2p_prefill_ack_d[rank][pa][1],
                rt.p2p_prefill_ack_d[rank][pb][0], rt.p2p_prefill_ack_d[rank][pb][1],
                rt.p2p_prefill_ack_d[pa][rank][0], rt.p2p_prefill_ack_d[pa][rank][1],
                rt.p2p_prefill_ack_d[pb][rank][0], rt.p2p_prefill_ack_d[pb][rank][1],
                rt.prefill_seq_d[rank], rt.prefill_done_d[rank], rows, eps,
                x_u32_out, x_scales, x_sums);
        };
        auto disp_qx = [&](auto nf_tag, auto nl_tag) {
            if (want_qxn) call_p2p(nf_tag, nl_tag, std::true_type{});
            else          call_p2p(nf_tag, nl_tag, std::false_type{});
        };
        if (nofence) {
            if (no_local) disp_qx(std::true_type{}, std::true_type{});
            else          disp_qx(std::true_type{}, std::false_type{});
        } else {
            if (no_local) disp_qx(std::false_type{}, std::true_type{});
            else          disp_qx(std::false_type{}, std::false_type{});
        }
        return hipGetLastError() == hipSuccess;
    }
    auto call_k = [&](auto nf_tag, auto nl_tag, auto qx_tag, auto rs_tag) {
        constexpr bool NF = decltype(nf_tag)::value;
        constexpr bool NL = decltype(nl_tag)::value;
        constexpr bool QX = decltype(qx_tag)::value;
        constexpr bool RS = decltype(rs_tag)::value;
        if (sym_tp3_ar_fp32_causal_enabled() && !RS) {
            sym_tp3_allreduce_bulk_fp16_gr_norm_kernel<NF, NL, QX, false, false, true><<<pf_ctas, 256u, 0, st>>>(
                rank, r_io, block_out, prev_inject, w_norm, gr_xn,
                rt.prefill_local_d[rank],
                rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
                rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
                rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
                rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
                rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
                rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
                rt.prefill_seq_d[rank], rt.prefill_done_d[rank], rows, eps,
                x_u32_out, x_scales, x_sums);
        } else if (sym_tp3_ar_gr_norm_batch4_rms_enabled()) {
            sym_tp3_allreduce_bulk_fp16_gr_norm_kernel<NF, NL, QX, RS, true><<<pf_ctas, 256u, 0, st>>>(
                rank, r_io, block_out, prev_inject, w_norm, gr_xn,
                rt.prefill_local_d[rank],
                rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
                rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
                rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
                rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
                rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
                rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
                rt.prefill_seq_d[rank], rt.prefill_done_d[rank], rows, eps,
                x_u32_out, x_scales, x_sums);
        } else {
            sym_tp3_allreduce_bulk_fp16_gr_norm_kernel<NF, NL, QX, RS, false><<<pf_ctas, 256u, 0, st>>>(
                rank, r_io, block_out, prev_inject, w_norm, gr_xn,
                rt.prefill_local_d[rank],
                rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
                rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
                rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
                rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
                rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
                rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
                rt.prefill_seq_d[rank], rt.prefill_done_d[rank], rows, eps,
                x_u32_out, x_scales, x_sums);
        }
    };
    auto dispatch_qx = [&](auto nf_tag, auto nl_tag) {
        if (ring_stagger) {
            if (want_qxn) call_k(nf_tag, nl_tag, std::true_type{}, std::true_type{});
            else          call_k(nf_tag, nl_tag, std::false_type{}, std::true_type{});
        } else {
            if (want_qxn) call_k(nf_tag, nl_tag, std::true_type{}, std::false_type{});
            else          call_k(nf_tag, nl_tag, std::false_type{}, std::false_type{});
        }
    };
    if (nofence) {
        if (no_local) dispatch_qx(std::true_type{}, std::true_type{});
        else          dispatch_qx(std::true_type{}, std::false_type{});
    } else {
        if (no_local) dispatch_qx(std::false_type{}, std::true_type{});
        else          dispatch_qx(std::false_type{}, std::false_type{});
    }
    return hipGetLastError() == hipSuccess;
}

// === HERD_ROCM_SYM_TP3_PF_MOE_AR_GR_NORM / HERD_ROCM_SYM_TP3_MOE_GR_NORM_NO_LOCAL / HERD_ROCM_SYM_TP3_MOE_GR_NORM_SHFL (MAKE_UNCONDITIONAL_ON / STRIP_LOSER_OFF, features/grouped-moe/src/musa_sym_tp3.hip:3915) ===
bool sym_tp3_pf_moe_ar_gr_norm_enabled() noexcept {
    static const bool kOn = sym_tp3_parse_toggle_01_env(
        "HERD_ROCM_SYM_TP3_PF_MOE_AR_GR_NORM", std::getenv("HERD_ROCM_SYM_TP3_PF_MOE_AR_GR_NORM"), true);
    return kOn;
}

static bool sym_tp3_moe_gr_norm_no_local_enabled() noexcept {
    static const bool kOn = sym_tp3_parse_toggle_01_env(
        "HERD_ROCM_SYM_TP3_MOE_GR_NORM_NO_LOCAL", std::getenv("HERD_ROCM_SYM_TP3_MOE_GR_NORM_NO_LOCAL"));
    return kOn;
}

static bool sym_tp3_moe_gr_norm_shfl_enabled() noexcept {
    static const bool kOn = sym_tp3_parse_toggle_01_env(
        "HERD_ROCM_SYM_TP3_MOE_GR_NORM_SHFL", std::getenv("HERD_ROCM_SYM_TP3_MOE_GR_NORM_SHFL"));
    return kOn;
}


static bool sym_tp3_kl_causal_probe_enabled() noexcept {
    static const bool kOn = sym_tp3_parse_toggle_01_env(
        "HERD_ROCM_TP3_KL_CAUSAL_PROBE", std::getenv("HERD_ROCM_TP3_KL_CAUSAL_PROBE"));
    return kOn;
}

// === HERD_ROCM_SYM_TP3_MOE_GR_NORM_NO_LOCAL / HERD_ROCM_SYM_TP3_MOE_GR_NORM_SHFL / HERD_ROCM_TP3_AR_FP32_CAUSAL / HERD_ROCM_SYM_TP3_AR_GR_NORM_BATCH4_RMS (STRIP_LOSER_OFF, features/grouped-moe/src/musa_sym_tp3.hip:4304) ===
    if (!rt.ready.load(std::memory_order_acquire) || rank < 0 || rank >= kSymTp3World) return false;
    if (sym_tp3_pf_tiktok_enabled()) return false;
    const int pf_max_rows = sym_tp3_prefill_max_rows();
    if (!r_io || !fo_inout || !d_buf || !ids || !wts || !prev_inject || !w_norm || !gr_xn || !stream) return false;
    if (rows < 1 || rows > pf_max_rows || dim != kSymTp3MaxDim || hc != 4 || n_used < 1) return false;
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(fo_inout) |
          reinterpret_cast<uintptr_t>(d_buf) | reinterpret_cast<uintptr_t>(w_norm) |
          reinterpret_cast<uintptr_t>(gr_xn)) & 15u) != 0u) return false;
    const bool want_qxn = (x_u32_out != nullptr && x_scales != nullptr && x_sums != nullptr);
    const int pa = (rank + 1) % kSymTp3World;
    const int pb = (rank + 2) % kSymTp3World;
    const unsigned pf_ctas = static_cast<unsigned>(sym_tp3_prefill_ctas());
    hipStream_t st = static_cast<hipStream_t>(stream);
    const bool nofence = sym_tp3_ar_nofence_enabled();
    const bool no_local = sym_tp3_moe_gr_norm_no_local_enabled();
    const bool shfl_rms = sym_tp3_moe_gr_norm_shfl_enabled();
    if (sym_tp3_kl_causal_probe_enabled()) {
        sym_tp3_kl_ar_local_probe(rank, layer, rt.p2p_active ? "bulk_gr_norm_p2p" : "bulk_gr_norm", fo_inout, d_buf, ids, wts, n_used, rows, dim, st);
    }
    if (!rt.p2p_active && sym_tp3_debug_ar_fp32_enabled()) {
        sym_tp3_debug_ar_fp32_probe(rank, fo_inout, d_buf, ids, wts, n_used, rows, dim, st);
    }
    if (rt.p2p_active) {
        auto call_p2p = [&](auto nf_tag, auto qx_tag, auto sr_tag) {
            constexpr bool NF = decltype(nf_tag)::value;
            constexpr bool QX = decltype(qx_tag)::value;
            constexpr bool SR = decltype(sr_tag)::value;
            sym_tp3_moe_sum_allreduce_bulk_fp16_gr_norm_p2p_kernel<NF, QX, SR><<<pf_ctas, 256u, 0, st>>>(
                rank, r_io, fo_inout, d_buf, ids, wts, n_used, prev_inject, w_norm, gr_xn,
                rt.prefill_local_d[rank],
                rt.p2p_prefill_buf_d[pa][rank][0], rt.p2p_prefill_buf_d[pa][rank][1],
                rt.p2p_prefill_buf_d[pb][rank][0], rt.p2p_prefill_buf_d[pb][rank][1],
                rt.p2p_prefill_buf_d[rank][pa][0], rt.p2p_prefill_buf_d[rank][pa][1],
                rt.p2p_prefill_buf_d[rank][pb][0], rt.p2p_prefill_buf_d[rank][pb][1],
                rt.p2p_prefill_flag_d[pa][rank][0], rt.p2p_prefill_flag_d[pa][rank][1],
                rt.p2p_prefill_flag_d[pb][rank][0], rt.p2p_prefill_flag_d[pb][rank][1],
                rt.p2p_prefill_flag_d[rank][pa][0], rt.p2p_prefill_flag_d[rank][pa][1],
                rt.p2p_prefill_flag_d[rank][pb][0], rt.p2p_prefill_flag_d[rank][pb][1],
                rt.p2p_prefill_ack_d[rank][pa][0], rt.p2p_prefill_ack_d[rank][pa][1],
                rt.p2p_prefill_ack_d[rank][pb][0], rt.p2p_prefill_ack_d[rank][pb][1],
                rt.p2p_prefill_ack_d[pa][rank][0], rt.p2p_prefill_ack_d[pa][rank][1],
                rt.p2p_prefill_ack_d[pb][rank][0], rt.p2p_prefill_ack_d[pb][rank][1],
                rt.prefill_seq_d[rank], rt.prefill_done_d[rank], rows, eps,
                x_u32_out, x_scales, x_sums);
        };
        auto disp_sr = [&](auto nf_tag, auto qx_tag) {
            if (shfl_rms) call_p2p(nf_tag, qx_tag, std::true_type{});
            else          call_p2p(nf_tag, qx_tag, std::false_type{});
        };
        if (nofence) {
            if (want_qxn) disp_sr(std::true_type{}, std::true_type{});
            else          disp_sr(std::true_type{}, std::false_type{});
        } else {
            if (want_qxn) disp_sr(std::false_type{}, std::true_type{});
            else          disp_sr(std::false_type{}, std::false_type{});
        }
        const hipError_t _kl_p2p_err = hipGetLastError();
        if (_kl_p2p_err == hipSuccess) sym_tp3_kl_ar_post_probe(rank, layer, "bulk_gr_norm_p2p", r_io, gr_xn, rows, dim, st);
        return _kl_p2p_err == hipSuccess;
    }
    auto call_k = [&](auto nf_tag, auto qx_tag, auto nl_tag, auto sr_tag) {
        constexpr bool NF = decltype(nf_tag)::value;
        constexpr bool QX = decltype(qx_tag)::value;
        constexpr bool NL = decltype(nl_tag)::value;
        constexpr bool SR = decltype(sr_tag)::value;
        if (sym_tp3_ar_fp32_causal_enabled()) {
            sym_tp3_moe_sum_allreduce_bulk_fp16_gr_norm_kernel<NF, QX, NL, SR, false, true><<<pf_ctas, 256u, 0, st>>>(
                rank, r_io, fo_inout, d_buf, ids, wts, n_used, prev_inject, w_norm, gr_xn,
                rt.prefill_local_d[rank],
                rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
                rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
                rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
                rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
                rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
                rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
                rt.prefill_seq_d[rank], rt.prefill_done_d[rank], rows, eps,
                x_u32_out, x_scales, x_sums);
        } else if (sym_tp3_ar_gr_norm_batch4_rms_enabled()) {
            sym_tp3_moe_sum_allreduce_bulk_fp16_gr_norm_kernel<NF, QX, NL, SR, true><<<pf_ctas, 256u, 0, st>>>(
                rank, r_io, fo_inout, d_buf, ids, wts, n_used, prev_inject, w_norm, gr_xn,
                rt.prefill_local_d[rank],
                rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
                rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
                rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
                rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
                rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
                rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
                rt.prefill_seq_d[rank], rt.prefill_done_d[rank], rows, eps,
                x_u32_out, x_scales, x_sums);
        } else {
            sym_tp3_moe_sum_allreduce_bulk_fp16_gr_norm_kernel<NF, QX, NL, SR, false><<<pf_ctas, 256u, 0, st>>>(
                rank, r_io, fo_inout, d_buf, ids, wts, n_used, prev_inject, w_norm, gr_xn,
                rt.prefill_local_d[rank],
                rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
                rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
                rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
                rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
                rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
                rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
                rt.prefill_seq_d[rank], rt.prefill_done_d[rank], rows, eps,
                x_u32_out, x_scales, x_sums);
        }
    };
    auto dispatch_nl_sr = [&](auto nf_tag, auto qx_tag) {
        if (no_local) {
            if (shfl_rms) call_k(nf_tag, qx_tag, std::true_type{}, std::true_type{});
            else          call_k(nf_tag, qx_tag, std::true_type{}, std::false_type{});
        } else {
            if (shfl_rms) call_k(nf_tag, qx_tag, std::false_type{}, std::true_type{});
            else          call_k(nf_tag, qx_tag, std::false_type{}, std::false_type{});
        }
    };
    if (nofence) {
        if (want_qxn) dispatch_nl_sr(std::true_type{}, std::true_type{});
        else          dispatch_nl_sr(std::true_type{}, std::false_type{});
    } else {
        if (want_qxn) dispatch_nl_sr(std::false_type{}, std::true_type{});
        else          dispatch_nl_sr(std::false_type{}, std::false_type{});
    }

// === HERD_ROCM_SYM_TP3_MOE_PRESUM_FULLCU (STRIP_LOSER_OFF, features/grouped-moe/src/musa_sym_tp3.hip:4758) ===
__global__ void __launch_bounds__(256)
sym_tp3_moe_sum_local_skip_neg_f4_kernel(const float* __restrict__ d_buf,
                                         const int32_t* __restrict__ ids,
                                         const float* __restrict__ wts,
                                         float* __restrict__ fo_inout,
                                         int n_used, int rows) {
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    const int j4_0 = tid * 2;
    const int j4_1 = j4_0 + 1;
    const int32_t* row_ids = ids + size_t(row) * size_t(n_used);
    const float* row_wts = wts + size_t(row) * size_t(n_used);
    const float4* d4 = reinterpret_cast<const float4*>(d_buf);
    float4* fo4 = reinterpret_cast<float4*>(fo_inout);
    const size_t fo_row_off = size_t(row) * 512u;
    float4 acc0 = fo4[fo_row_off + size_t(j4_0)];
    float4 acc1 = fo4[fo_row_off + size_t(j4_1)];
    for (int k = 0; k < n_used; ++k) {
        if (row_ids[k] >= 0) {
            const float w = row_wts[k];
            const size_t d_base = (size_t(row) * size_t(n_used) + size_t(k)) * 512u;
            const float4 v0 = d4[d_base + size_t(j4_0)];
            const float4 v1 = d4[d_base + size_t(j4_1)];
            acc0.x += w * v0.x;
            acc0.y += w * v0.y;
            acc0.z += w * v0.z;
            acc0.w += w * v0.w;
            acc1.x += w * v1.x;
            acc1.y += w * v1.y;
            acc1.z += w * v1.z;
            acc1.w += w * v1.w;
        }
    }
    fo4[fo_row_off + size_t(j4_0)] = acc0;
    fo4[fo_row_off + size_t(j4_1)] = acc1;
}

// === HERD_ROCM_SYM_TP3_MOE_PRESUM_FULLCU / HERD_ROCM_SYM_TP3_AR_NOFENCE (STRIP_LOSER_OFF, features/grouped-moe/src/musa_sym_tp3.hip:4817) ===
            const unsigned pf_ctas = static_cast<unsigned>(sym_tp3_prefill_ctas());
                const int n_vec8 = m * (n_embd >> 3);
                const bool use_presum = sym_tp3_moe_presum_fullcu_enabled() && (n_embd == kSymTp3MaxDim);
                if (use_presum) {
                    sym_tp3_moe_sum_local_skip_neg_f4_kernel<<<unsigned(m), 256u, 0, st>>>(
                        d_chunk, ids_chunk, wts_chunk, fo_chunk, n_used, m);
                    if (hipGetLastError() != hipSuccess) return false;
                    if (sym_tp3_ar_nofence_enabled()) {
                        launch_sym_tp3_bulk_fp16<false, true>(pf_ctas, st, 
                            rank, fo_chunk, rt.prefill_local_d[rank],
                            rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
                            rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
                            rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
                            rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
                            rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
                            rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
                            rt.prefill_seq_d[rank], rt.prefill_done_d[rank], n_vec8,
                            nullptr, nullptr, nullptr, 0);
                    } else {
                        launch_sym_tp3_bulk_fp16<false, false>(pf_ctas, st, 
                            rank, fo_chunk, rt.prefill_local_d[rank],
                            rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
                            rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
                            rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
                            rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
                            rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
                            rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
                            rt.prefill_seq_d[rank], rt.prefill_done_d[rank], n_vec8,
                            nullptr, nullptr, nullptr, 0);
                    }
                } else if (sym_tp3_ar_nofence_enabled()) {
                    launch_sym_tp3_bulk_fp16<true, true>(pf_ctas, st, 
                        rank, fo_chunk, rt.prefill_local_d[rank],
                        rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
                        rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
                        rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
                        rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
                        rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
                        rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
                        rt.prefill_seq_d[rank], rt.prefill_done_d[rank], n_vec8,
                        d_chunk, ids_chunk, wts_chunk, n_used);
                } else {
                    launch_sym_tp3_bulk_fp16<true, false>(pf_ctas, st, 
                        rank, fo_chunk, rt.prefill_local_d[rank],
                        rt.prefill_buf_d[rank][rank][0], rt.prefill_buf_d[rank][rank][1],
                        rt.prefill_buf_d[rank][pa][0], rt.prefill_buf_d[rank][pa][1],
                        rt.prefill_buf_d[rank][pb][0], rt.prefill_buf_d[rank][pb][1],
                        rt.prefill_flag_d[rank][rank][0], rt.prefill_flag_d[rank][rank][1],
                        rt.prefill_flag_d[rank][pa][0], rt.prefill_flag_d[rank][pa][1],
                        rt.prefill_flag_d[rank][pb][0], rt.prefill_flag_d[rank][pb][1],
                        rt.prefill_seq_d[rank], rt.prefill_done_d[rank], n_vec8,
                        d_chunk, ids_chunk, wts_chunk, n_used);
                }

// === HERD_ROCM_GDN_PF_COLS (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/musa_sym_tp3.hip:4862) ===
int gdn_pf_cols_env() noexcept {
    static const int cols = []() -> int {
        const char* v = std::getenv("HERD_ROCM_GDN_PF_COLS");
        if (!v || v[0] == '\0') return 8;
        if (std::strcmp(v, "0") == 0) return 0;
        if (std::strcmp(v, "4") == 0) return 4;
        if (std::strcmp(v, "8") == 0) return 8;
        if (std::strcmp(v, "16") == 0) return 16;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_GDN_PF_COLS='%s' (expected unset, empty, 0, 4, 8, or 16)\n", v);
        std::abort();
    }();
    return cols;
}

// === HERD_ROCM_GDN_PF_NORM_OUT_SYNC_OPT (STRIP_LOSER_OFF, features/grouped-moe/src/musa_sym_tp3.hip:4900) ===
__global__ void gdn_norm_split_opt_kernel(float* __restrict__ qkv, int dim, int k_heads, size_t row_n, float norm_eps) {
    __shared__ float part_q[8];
    __shared__ float part_k[8];
    const int hk = blockIdx.x % k_heads, j = threadIdx.x;
    float* x = qkv + size_t(blockIdx.x / k_heads) * row_n;
    float* qp = x + size_t(hk) * dim + j;
    float* kp = x + size_t(dim) * k_heads + size_t(hk) * dim + j;
    const float q = *qp, k = *kp;
    const float wq = gdn_warp_sum(q * q);
    const float wk = gdn_warp_sum(k * k);
    if ((j & 31) == 0) {
        const int wid = j >> 5;
        part_q[wid] = wq;
        part_k[wid] = wk;
    }
    __syncthreads();
    float qs = 0.0f, ks = 0.0f;
    const int nw = int(blockDim.x) / kGdnWarp;
    for (int idx = 0; idx < nw; ++idx) {
        qs += part_q[idx];
        ks += part_k[idx];
    }
    *qp = q / sqrtf(qs + norm_eps) * (1.0f / sqrtf(float(dim)));
    *kp = k / sqrtf(ks + norm_eps);
}

// === HERD_ROCM_GDN_PF_NORM_OUT_SYNC_OPT (STRIP_LOSER_OFF, features/grouped-moe/src/musa_sym_tp3.hip:4995) ===
template <bool SIGMOID = true>
__global__ void gdn_out_split_opt_kernel(float* __restrict__ out, const float* __restrict__ z,
                                         const float* __restrict__ o_norm, int dim, float norm_eps) {
    __shared__ float part[8];
    const size_t at = size_t(blockIdx.x) * dim + threadIdx.x;
    const float o = out[at];
    const float wo = gdn_warp_sum(o * o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = wo;
    __syncthreads();
    float os = 0.0f;
    const int nw = int(blockDim.x) / kGdnWarp;
    for (int idx = 0; idx < nw; ++idx) os += part[idx];
    const float gate = z[at];
    const float g = SIGMOID ? gdn_sigmoid(gate) : (gate * gdn_sigmoid(gate));
    out[at] = o / sqrtf(os / float(dim) + norm_eps) * o_norm[threadIdx.x] * g;
}

// === HERD_ROCM_GDN_SEQS_SPLIT_COLS (STRIP_LOSER_OFF, features/grouped-moe/src/musa_sym_tp3.hip:5025) ===
struct GdnSeqStates32 {
    int n = 0;
    int first[32] = {};
    int rows[32] = {};
    float* state[32] = {};
    float* snap[32] = {};
};

// === HERD_ROCM_GDN_SEQS_SPLIT_COLS (STRIP_LOSER_OFF, features/grouped-moe/src/musa_sym_tp3.hip:5026) ===
template <int PER, int COLS>
__global__ void __launch_bounds__(COLS * 32)
gdn_state_seqs_split_kernel(const float* __restrict__ qkv, const float* __restrict__ decay,
                            const float* __restrict__ share, const GdnSeqStates32 seqs,
                            float* __restrict__ out, int dim, int n_head, int k_heads) {
    const int k = blockIdx.y;
    if (k >= seqs.n) return;
    const size_t row0 = size_t(seqs.first[k]);
    const size_t row_n = (2 * size_t(k_heads) + n_head) * dim;
    const size_t d_inner = size_t(dim) * n_head;
    const float* q = qkv + row0 * row_n;
    const float* dc = decay + row0 * n_head;
    const float* sh = share + row0 * n_head;
    float* o = out + row0 * d_inner;
    const unsigned sn = seqs.snap[k] ? 1u : 0u;
    gdn_state_reg_split_body<PER>(q, dc, sh, seqs.state[k], o, dim, n_head, k_heads, seqs.rows[k], seqs.snap[k], 0, sn);
}

// === HERD_ROCM_GDN_SEQS_SPLIT_COLS (STRIP_LOSER_OFF, features/grouped-moe/src/musa_sym_tp3.hip:5027) ===
static int gdn_seqs_split_cols_env() noexcept {
    static const int v = []() noexcept -> int {
        const char* s = std::getenv("HERD_ROCM_GDN_SEQS_SPLIT_COLS");
        if (!s || s[0] == 0) return 0;
        if (std::strcmp(s, "0") == 0) return 0;
        if (std::strcmp(s, "4") == 0) return 4;
        if (std::strcmp(s, "8") == 0) return 8;
        if (std::strcmp(s, "16") == 0) return 16;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_GDN_SEQS_SPLIT_COLS=%s (expected 0, 4, 8, or 16)\n", s);
        std::abort();
    }();
    return v;
}

// === HERD_ROCM_GDN_SEQS_SPLIT_COLS (STRIP_LOSER_OFF, features/grouped-moe/src/musa_sym_tp3.hip:5028) ===
template <int COLS>
static void launch_gdn_state_seqs_split_cols(dim3 blocks, hipStream_t st,
                                             const float* qkv, const float* alpha, const float* beta,
                                             const GdnSeqStates32& seqs, float* out,
                                             int dim, int n_head, int k_heads) {
    constexpr int threads = COLS * kGdnWarp;
    switch (dim / kGdnWarp) {
    case 1:
        gdn_state_seqs_split_kernel<1, COLS><<<blocks, threads, 0, st>>>(
            qkv, alpha, beta, seqs, out, dim, n_head, k_heads);
        break;
    case 2:
        gdn_state_seqs_split_kernel<2, COLS><<<blocks, threads, 0, st>>>(
            qkv, alpha, beta, seqs, out, dim, n_head, k_heads);
        break;
    case 4:
        gdn_state_seqs_split_kernel<4, COLS><<<blocks, threads, 0, st>>>(
            qkv, alpha, beta, seqs, out, dim, n_head, k_heads);
        break;
    case 8:
        gdn_state_seqs_split_kernel<8, COLS><<<blocks, threads, 0, st>>>(
            qkv, alpha, beta, seqs, out, dim, n_head, k_heads);
        break;
    default:
        break;
    }
}

// === HERD_ROCM_GDN_PF_COLS / HERD_ROCM_GDN_SEQS_SPLIT_COLS / HERD_ROCM_GDN_PF_NORM_OUT_SYNC_OPT (MAKE_UNCONDITIONAL_VAL / STRIP_LOSER_OFF, features/grouped-moe/src/musa_sym_tp3.hip:5031) ===
bool rocm_gdn_step_sigmoid_split(float* qkv, float* alpha, float* beta,
                                 const float* dt, const float* a, float* s,
                                 const float* z, const float* o_norm, float* out,
                                 int dim, int n_head, int k_heads, int rows,
                                 float norm_eps, void* stream,
                                 float* snap, size_t stride, unsigned snaps) noexcept {
    const int cols = gdn_pf_cols_env();
    if (cols <= 0 || rows <= kSymTp3MaxRows || dim <= 0 || (dim % kGdnWarp) != 0 || dim > 256 ||
        (dim % cols) != 0 || n_head <= 0 || k_heads <= 0) {
        return false;
    }
    const int per_w = dim / kGdnWarp;
    if (per_w != 1 && per_w != 2 && per_w != 4 && per_w != 8) return false;
    hipStream_t st = static_cast<hipStream_t>(stream);
    const size_t row_n = (2 * size_t(k_heads) + n_head) * dim;
    const int gates = rows * n_head;
    const int blocks = n_head * (dim / cols);
    const unsigned sn = snap ? snaps : 0u;
    if (gdn_pf_norm_out_sync_opt_enabled()) gdn_norm_split_opt_kernel<<<rows * k_heads, dim, 0, st>>>(qkv, dim, k_heads, row_n, norm_eps);
    else gdn_norm_split_kernel<<<rows * k_heads, dim, 0, st>>>(qkv, dim, k_heads, row_n, norm_eps);
    gdn_gates_split_kernel<<<(gates + 255) / 256, 256, 0, st>>>(alpha, beta, dt, a, n_head, gates);
    if (cols == 4) {
        launch_gdn_state_split_cols<4>(blocks, st, qkv, alpha, beta, s, out, dim, n_head, k_heads, rows, snap, stride, sn);
    } else if (cols == 8) {
        launch_gdn_state_split_cols<8>(blocks, st, qkv, alpha, beta, s, out, dim, n_head, k_heads, rows, snap, stride, sn);
    } else if (cols == 16) {
        launch_gdn_state_split_cols<16>(blocks, st, qkv, alpha, beta, s, out, dim, n_head, k_heads, rows, snap, stride, sn);
    } else {
        return false;
    }
    if (gdn_pf_norm_out_sync_opt_enabled()) gdn_out_split_opt_kernel<true><<<rows * n_head, dim, 0, st>>>(out, z, o_norm, dim, norm_eps);
    else gdn_out_split_kernel<true><<<rows * n_head, dim, 0, st>>>(out, z, o_norm, dim, norm_eps);
    return hipGetLastError() == hipSuccess;
}

bool rocm_gdn_step_seqs_sigmoid_split(float* qkv, float* alpha, float* beta,
                                      const float* dt, const float* a,
                                      int n_seqs, const int* first, const int* seq_rows,
                                      float* const* states, float* const* snaps,
                                      const float* z, const float* o_norm, float* out,
                                      int dim, int n_head, int k_heads, int rows,
                                      float norm_eps, void* stream) noexcept {
    const int cols = gdn_seqs_split_cols_env();
    if (cols <= 0 || n_seqs < 1 || n_seqs > 32 || dim <= 0 || (dim % kGdnWarp) != 0 || dim > 256 ||
        (dim % cols) != 0 || n_head <= 0 || k_heads <= 0) {
        return false;
    }
    const int per_w = dim / kGdnWarp;
    if (per_w != 1 && per_w != 2 && per_w != 4 && per_w != 8) return false;
    GdnSeqStates32 ss;
    ss.n = n_seqs;
    for (int i = 0; i < n_seqs; ++i) {
        ss.first[i] = first[i];
        ss.rows[i] = seq_rows[i];
        ss.state[i] = states[i];
        ss.snap[i] = snaps[i];
    }
    hipStream_t st = static_cast<hipStream_t>(stream);
    const size_t row_n = (2 * size_t(k_heads) + n_head) * dim;
    const int gates = rows * n_head;
    const dim3 blocks(unsigned(n_head * (dim / cols)), unsigned(n_seqs));
    if (gdn_pf_norm_out_sync_opt_enabled()) gdn_norm_split_opt_kernel<<<rows * k_heads, dim, 0, st>>>(qkv, dim, k_heads, row_n, norm_eps);
    else gdn_norm_split_kernel<<<rows * k_heads, dim, 0, st>>>(qkv, dim, k_heads, row_n, norm_eps);
    gdn_gates_split_kernel<<<(gates + 255) / 256, 256, 0, st>>>(alpha, beta, dt, a, n_head, gates);
    if (cols == 4) {
        launch_gdn_state_seqs_split_cols<4>(blocks, st, qkv, alpha, beta, ss, out, dim, n_head, k_heads);
    } else if (cols == 8) {
        launch_gdn_state_seqs_split_cols<8>(blocks, st, qkv, alpha, beta, ss, out, dim, n_head, k_heads);
    } else if (cols == 16) {
        launch_gdn_state_seqs_split_cols<16>(blocks, st, qkv, alpha, beta, ss, out, dim, n_head, k_heads);
    } else {
        return false;
    }
    if (gdn_pf_norm_out_sync_opt_enabled()) gdn_out_split_opt_kernel<true><<<rows * n_head, dim, 0, st>>>(out, z, o_norm, dim, norm_eps);
    else gdn_out_split_kernel<true><<<rows * n_head, dim, 0, st>>>(out, z, o_norm, dim, norm_eps);
    return hipGetLastError() == hipSuccess;
}

// === HERD_ROCM_ATTN_VALUE_SPLIT / HERD_ROCM_ATTN_SCORE_SPLIT / HERD_ROCM_ATTN_SCORE_SM_OPT (MAKE_UNCONDITIONAL_VAL / STRIP_LOSER_OFF / MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/musa_sym_tp3.hip:5077) ===
static int avs_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_ROCM_ATTN_VALUE_SPLIT");
        if (!v || v[0] == 0) return 4;
        if (v[0] == 48 && v[1] == 0) return 0;
        if (v[0] == 49 && v[1] == 0) return 1;
        if (v[0] == 50 && v[1] == 0) return 2;
        if (v[0] == 51 && v[1] == 0) return 3;
        if (v[0] == 52 && v[1] == 0) return 4;
        if (v[0] == 53 && v[1] == 0) return 5;
        if (v[0] == 54 && v[1] == 0) return 6;
        if (v[0] == 55 && v[1] == 0) return 7;
        if (v[0] == 56 && v[1] == 0) return 8;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_ATTN_VALUE_SPLIT=%s (expected 0/1/2/3/4/5/6/7/8)\n", v);
        std::abort();
    }();
    return mode;
}
static bool avs_enabled() noexcept { return avs_mode() != 0; }
static int avs_score_split() noexcept {
    static const int v = []() noexcept -> int {
        const char* s = std::getenv("HERD_ROCM_ATTN_SCORE_SPLIT");
        if (!s || s[0] == 0) return 0;
        if (std::strcmp(s, "0") == 0) return 0;
        if (std::strcmp(s, "1") == 0) return 1;
        if (std::strcmp(s, "2") == 0) return 2;
        if (std::strcmp(s, "3") == 0) return 3;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_ATTN_SCORE_SPLIT=%s (expected 0..3)\n", s);
        std::abort();
    }();
    return v;
}

static bool avs_score_sm_opt() noexcept {
    static const bool en = []() noexcept -> bool {
        const char* v = std::getenv("HERD_ROCM_ATTN_SCORE_SM_OPT");
        if (!v || v[0] == 0) return true;
        if (v[0] == 48 && v[1] == 0) return false;
        if (v[0] == 49 && v[1] == 0) return true;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_ATTN_SCORE_SM_OPT=%s (expected 0/1)\n", v);
        std::abort();
    }();
    return en;
}


// === HERD_ROCM_ATTN_VALUE_SPLIT (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/musa_sym_tp3.hip:5097) ===
__global__ void __launch_bounds__(256)
herd_attn_score_d256_kernel(const float* __restrict__ q,
                            const half* __restrict__ kcache,
                            float* __restrict__ score,
                            int n_keys, int n_head, int kv_heads, int per,
                            long long pos, int tokens, float scale,
                            const long long* __restrict__ at) {
    const int warp_in_blk = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int unit = int(blockIdx.x) * (int(blockDim.x) >> 5) + warp_in_blk;
    const int key = unit / kv_heads;
    const int g = unit % kv_heads;
    const long long p = at ? *at : pos;
    const int span = int(p + tokens);
    if (key >= span) return;
    const half* k_row = kcache + (size_t(key) * kv_heads + g) * kAvsDim;
    const half2* k2 = reinterpret_cast<const half2*>(k_row) + lane * 4;
    float kv[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(k2[i]);
        kv[i * 2 + 0] = f.x;
        kv[i * 2 + 1] = f.y;
    }
    const float* q_base = q + size_t(g * per) * kAvsDim + lane * 8;
    float* s_base = score + size_t(g * per) * n_keys + key;
    for (int t = 0; t < tokens; ++t, q_base += size_t(n_head) * kAvsDim, s_base += size_t(n_head) * n_keys) {
        for (int h = 0; h < per; ++h) {
            const float4 q0 = *reinterpret_cast<const float4*>(q_base + size_t(h) * kAvsDim);
            const float4 q1 = *reinterpret_cast<const float4*>(q_base + size_t(h) * kAvsDim + 4);
            float acc = q0.x * kv[0] + q0.y * kv[1] + q0.z * kv[2] + q0.w * kv[3]
                      + q1.x * kv[4] + q1.y * kv[5] + q1.z * kv[6] + q1.w * kv[7];
            acc += __shfl_xor_sync(0xffffffffu, acc, 16);
            acc += __shfl_xor_sync(0xffffffffu, acc, 8);
            acc += __shfl_xor_sync(0xffffffffu, acc, 4);
            acc += __shfl_xor_sync(0xffffffffu, acc, 2);
            acc += __shfl_xor_sync(0xffffffffu, acc, 1);
            if (lane == 0) s_base[size_t(h) * n_keys] = acc * scale;
        }
    }
}

// === HERD_ROCM_ATTN_VALUE_SPLIT (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/musa_sym_tp3.hip:5098) ===
__global__ void __launch_bounds__(256)
herd_attn_softmax_d256_kernel(float* __restrict__ score,
                              int n_keys, int n_head,
                              long long pos, int tokens,
                              const long long* __restrict__ at) {
    __shared__ float s_part[8];
    const int h = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const long long p = at ? *at : pos;
    const int n = int(p + t + 1);
    const int span = int(p + tokens);
    float* row = score + (size_t(t) * n_head + h) * n_keys;
    float mx = -INFINITY;
    for (int j = tid; j < n; j += 256) mx = fmaxf(mx, row[j]);
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    if (lane == 0) s_part[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_part[lane] : -INFINITY;
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
        if (lane == 0) s_part[0] = v;
    }
    __syncthreads();
    mx = s_part[0];
    float sum = 0.0f;
    for (int j = tid; j < n; j += 256) {
        const float e = (mx == -INFINITY) ? 0.0f : expf(row[j] - mx);
        row[j] = e;
        sum += e;
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 16);
    sum += __shfl_xor_sync(0xffffffffu, sum, 8);
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    if (lane == 0) s_part[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_part[lane] : 0.0f;
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (lane == 0) s_part[0] = v;
    }
    __syncthreads();
    const float inv = (s_part[0] > 0.0f) ? (1.0f / s_part[0]) : 0.0f;
    for (int j = tid; j < n; j += 256) row[j] *= inv;
    for (int j = n + tid; j < span; j += 256) row[j] = 0.0f;
}

// === HERD_ROCM_ATTN_VALUE_SPLIT (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/musa_sym_tp3.hip:5099) ===
template <int PER>
__global__ void __launch_bounds__(256)
herd_attn_value_split_d256_kernel(const float* __restrict__ score,
                                  const half* __restrict__ vcache,
                                  float* __restrict__ partial,
                                  int n_keys, int n_head, int kv_heads,
                                  long long pos, int rows, int parts, int chunk_k,
                                  const long long* __restrict__ at) {
    (void)rows;
    (void)rows;
    __shared__ float sums[PER][kAvsShares][32];
    const int lane = int(threadIdx.x) & 31;
    const int share = int(threadIdx.x) >> 5;
    const int group = int(blockIdx.x) >> 3;
    const int dim = (int(blockIdx.x) & 7) * 32 + lane;
    const int part = int(blockIdx.y);
    const int tok = int(blockIdx.z);
    const long long end = (at ? *at : pos) + tok + 1;
    const long long r0 = (long long)part * chunk_k;
    const long long r1 = r0 + chunk_k;
    const long long last = (end < r1) ? end : r1;
    float acc[PER];
#pragma unroll
    for (int h = 0; h < PER; ++h) acc[h] = 0.0f;
    const float* s_base = score + (size_t(tok) * n_head + group * PER) * n_keys;
    for (long long r = r0 + share; r < last; r += kAvsShares) {
        const float v = __half2float(vcache[(size_t(r) * kv_heads + group) * kAvsDim + dim]);
#pragma unroll
        for (int h = 0; h < PER; ++h) {
            acc[h] = fmaf(s_base[size_t(h) * n_keys + size_t(r)], v, acc[h]);
        }
    }
#pragma unroll
    for (int h = 0; h < PER; ++h) sums[h][share][lane] = acc[h];
    __syncthreads();
    if (share == 0) {
#pragma unroll
        for (int h = 0; h < PER; ++h) {
            float total = sums[h][0][lane];
#pragma unroll
            for (int s = 1; s < kAvsShares; ++s) total += sums[h][s][lane];
            partial[((size_t(tok) * n_head + group * PER + h) * parts + part) * kAvsDim + dim] = total;
        }
    }
}

// === HERD_ROCM_ATTN_SCORE_SPLIT (STRIP_LOSER_OFF, features/grouped-moe/src/musa_sym_tp3.hip:5100) ===
template <int PER, int BLOCK_T>
__global__ void __launch_bounds__(BLOCK_T)
herd_attn_score_d256_k2_0ulp_kernel(const float* __restrict__ q,
                                    const half* __restrict__ kcache,
                                    float* __restrict__ score,
                                    int n_keys, int n_head, int kv_heads,
                                    long long pos, int tokens, float scale,
                                    const long long* __restrict__ at) {
    const int warp_in_blk = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int unit = int(blockIdx.x) * (BLOCK_T >> 5) + warp_in_blk;
    const int k_groups = (n_keys + 1) >> 1;
    const int k_grp = unit % k_groups;
    const int g = unit / k_groups;
    if (g >= kv_heads) return;
    const int key0 = k_grp << 1;
    const long long p = at ? *at : pos;
    const int span = int(p + tokens);
    if (key0 >= span) return;
    const size_t k_stride = size_t(kv_heads) * kAvsDim;
    const half* k_base = kcache + (size_t(key0) * kv_heads + g) * kAvsDim + 4 * lane;
    const bool v1 = (key0 + 1) < span;
    const unsigned long long b0_0 = *reinterpret_cast<const unsigned long long*>(k_base);
    const unsigned long long b1_0 = *reinterpret_cast<const unsigned long long*>(k_base + 128);
    const unsigned long long b0_1 = v1 ? *reinterpret_cast<const unsigned long long*>(k_base + k_stride) : 0ull;
    const unsigned long long b1_1 = v1 ? *reinterpret_cast<const unsigned long long*>(k_base + k_stride + 128) : 0ull;
    float x0[2][4], x1[2][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        x0[0][j] = __half2float(__ushort_as_half((unsigned short)(b0_0 >> (16 * j))));
        x1[0][j] = __half2float(__ushort_as_half((unsigned short)(b1_0 >> (16 * j))));
        x0[1][j] = __half2float(__ushort_as_half((unsigned short)(b0_1 >> (16 * j))));
        x1[1][j] = __half2float(__ushort_as_half((unsigned short)(b1_1 >> (16 * j))));
    }
    const float* q_base = q + size_t(g * PER) * kAvsDim + 4 * lane;
    float* s_base = score + size_t(g * PER) * n_keys + key0;
    for (int t = 0; t < tokens; ++t, q_base += size_t(n_head) * kAvsDim, s_base += size_t(n_head) * n_keys) {
#pragma unroll
        for (int h = 0; h < PER; ++h) {
            const float* qh = q_base + size_t(h) * kAvsDim;
            const float4 y0 = *reinterpret_cast<const float4*>(qh);
            const float4 y1 = *reinterpret_cast<const float4*>(qh + 128);
            float a0 = 0.0f, a1 = 0.0f;
            a0 += y0.x * x0[0][0]; a0 += y0.y * x0[0][1]; a0 += y0.z * x0[0][2]; a0 += y0.w * x0[0][3];
            a0 += y1.x * x1[0][0]; a0 += y1.y * x1[0][1]; a0 += y1.z * x1[0][2]; a0 += y1.w * x1[0][3];
            a1 += y0.x * x0[1][0]; a1 += y0.y * x0[1][1]; a1 += y0.z * x0[1][2]; a1 += y0.w * x0[1][3];
            a1 += y1.x * x1[1][0]; a1 += y1.y * x1[1][1]; a1 += y1.z * x1[1][2]; a1 += y1.w * x1[1][3];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a0 += __shfl_down_sync(0xffffffffu, a0, off);
                a1 += __shfl_down_sync(0xffffffffu, a1, off);
            }
            if (lane == 0) {
                float* sh = s_base + size_t(h) * n_keys;
                sh[0] = a0 * scale;
                if (v1) sh[1] = a1 * scale;
            }
        }
    }
}

// === HERD_ROCM_ATTN_SCORE_SM_OPT / HERD_ROCM_ATTN_VALUE_SPLIT (MAKE_UNCONDITIONAL_ON / MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/musa_sym_tp3.hip:5269) ===
__global__ void __launch_bounds__(256)
herd_attn_score_d256_0ulp_kernel(const float* __restrict__ q,
                                 const half* __restrict__ kcache,
                                 float* __restrict__ score,
                                 int n_keys, int n_head, int kv_heads, int per,
                                 long long pos, int tokens, float scale,
                                 const long long* __restrict__ at) {
    const int warp_in_blk = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int unit = int(blockIdx.x) * (int(blockDim.x) >> 5) + warp_in_blk;
    const int key = unit / kv_heads;
    const int g = unit % kv_heads;
    const long long p = at ? *at : pos;
    const int span = int(p + tokens);
    if (key >= span) return;
    const half* k_row = kcache + (size_t(key) * kv_heads + g) * kAvsDim;
    const unsigned long long b0 = *reinterpret_cast<const unsigned long long*>(k_row + 4 * lane);
    const unsigned long long b1 = *reinterpret_cast<const unsigned long long*>(k_row + 128 + 4 * lane);
    float x0[4], x1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        x0[j] = __half2float(__ushort_as_half((unsigned short)(b0 >> (16 * j))));
        x1[j] = __half2float(__ushort_as_half((unsigned short)(b1 >> (16 * j))));
    }
    const float* q_base = q + size_t(g * per) * kAvsDim + 4 * lane;
    float* s_base = score + size_t(g * per) * n_keys + key;
    for (int t = 0; t < tokens; ++t, q_base += size_t(n_head) * kAvsDim, s_base += size_t(n_head) * n_keys) {
        for (int h = 0; h < per; ++h) {
            const float* qh = q_base + size_t(h) * kAvsDim;
            const float4 y0 = *reinterpret_cast<const float4*>(qh);
            const float4 y1 = *reinterpret_cast<const float4*>(qh + 128);
            float acc = 0.0f;
            acc += y0.x * x0[0];
            acc += y0.y * x0[1];
            acc += y0.z * x0[2];
            acc += y0.w * x0[3];
            acc += y1.x * x1[0];
            acc += y1.y * x1[1];
            acc += y1.z * x1[2];
            acc += y1.w * x1[3];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
            if (lane == 0) s_base[size_t(h) * n_keys] = acc * scale;
        }
    }
}

// === HERD_ROCM_ATTN_SCORE_SM_OPT / HERD_ROCM_ATTN_VALUE_SPLIT (MAKE_UNCONDITIONAL_ON / MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/musa_sym_tp3.hip:5270) ===
__global__ void __launch_bounds__(256)
herd_attn_softmax_d256_0ulp_kernel(float* __restrict__ score,
                                   int n_keys, int n_head,
                                   long long pos, int tokens,
                                   const long long* __restrict__ at) {
    __shared__ float part[8];
    const int h = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const long long p = at ? *at : pos;
    const int n = int(p + t + 1);
    const int span = int(p + tokens);
    float* row = score + (size_t(t) * n_head + h) * n_keys;
    float mx = -INFINITY;
    for (int j = tid; j < n; j += 256) mx = fmaxf(mx, row[j]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) part[warp] = mx;
    __syncthreads();
    mx = part[0];
    for (int k = 1; k < 8; ++k) mx = fmaxf(mx, part[k]);
    __syncthreads();
    float sum = 0.0f;
    for (int j = tid; j < n; j += 256) {
        const float e = (mx == -INFINITY) ? 0.0f : expf(row[j] - mx);
        row[j] = e;
        sum += e;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) part[warp] = sum;
    __syncthreads();
    sum = 0.0f;
    for (int k = 0; k < 8; ++k) sum += part[k];
    __syncthreads();
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int j = tid; j < n; j += 256) row[j] *= inv;
    for (int j = n + tid; j < span; j += 256) row[j] = 0.0f;
}

// === HERD_ROCM_ATTN_VALUE_SPLIT (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/musa_sym_tp3.hip:5271) ===
template <int PER>
__global__ void __launch_bounds__(128)
herd_attn_value_s32_split_0ulp_kernel(const float* __restrict__ score,
                                      const half* __restrict__ vcache,
                                      float* __restrict__ partial,
                                      int n_keys, int n_head, int kv_heads,
                                      long long pos,
                                      const long long* __restrict__ at) {
    // 128 threads = 4 shares x 32 dims; grid=(kv_heads*8, 8, rows) -> all 32 shares covered!
    // ZERO SMEM, ZERO __syncthreads(), EXACT j = s, s+32, s+64... order!
    const int lane = int(threadIdx.x) & 31;
    const int s = (int(blockIdx.y) << 2) + (int(threadIdx.x) >> 5);
    const int g = int(blockIdx.x) >> 3;
    const int d = (int(blockIdx.x) & 7) * 32 + lane;
    const int tok = int(blockIdx.z);
    const long long p = at ? *at : pos;
    const int span = int(p + tok + 1);
    const size_t v_stride = size_t(kv_heads) * kAvsDim;
    const half* vp = vcache + size_t(g) * kAvsDim + d;
    const float* s_base = score + (size_t(tok) * n_head + g * PER) * n_keys;
    float acc[PER];
#pragma unroll
    for (int h = 0; h < PER; ++h) acc[h] = 0.0f;
    for (int j = s; j < span; j += 32) {
        const float v = __half2float(vp[size_t(j) * v_stride]);
#pragma unroll
        for (int h = 0; h < PER; ++h) acc[h] += s_base[size_t(h) * n_keys + size_t(j)] * v;
    }
#pragma unroll
    for (int h = 0; h < PER; ++h) {
        partial[((size_t(tok) * n_head + g * PER + h) * 32u + size_t(s)) * kAvsDim + d] = acc[h];
    }
}

// === HERD_ROCM_ATTN_VALUE_SPLIT (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/musa_sym_tp3.hip:5331) ===
__global__ void __launch_bounds__(128)
herd_attn_value_s32_h1_u8_0ulp_kernel(const float* __restrict__ score,
                                      const half* __restrict__ vcache,
                                      float* __restrict__ partial,
                                      int n_keys, int n_head, int kv_heads, int per,
                                      long long pos,
                                      const long long* __restrict__ at) {
    // 128 threads = 4 shares x 32 dims, HP=1, 8-deep unroll MLP, strict 0-ULP!
    const int lane = int(threadIdx.x) & 31;
    const int s = (int(blockIdx.y) << 2) + (int(threadIdx.x) >> 5);
    const int bx = int(blockIdx.x);
    const int d_tile = bx & 7;
    const int gh = bx >> 3;
    const int g = gh / per;
    const int h0 = gh % per;
    const int d = d_tile * 32 + lane;
    const int tok = int(blockIdx.z);
    const long long p = at ? *at : pos;
    const int span = int(p + tok + 1);
    const size_t v_stride = size_t(kv_heads) * kAvsDim;
    const half* vp = vcache + size_t(g) * kAvsDim + d;
    const float* s_base = score + (size_t(tok) * n_head + g * per + h0) * n_keys;
    float acc = 0.0f;
    int j = s;
    for (; j + 224 < span; j += 256) {
        const float v0 = __half2float(vp[size_t(j + 0) * v_stride]);
        const float v1 = __half2float(vp[size_t(j + 32) * v_stride]);
        const float v2 = __half2float(vp[size_t(j + 64) * v_stride]);
        const float v3 = __half2float(vp[size_t(j + 96) * v_stride]);
        const float v4 = __half2float(vp[size_t(j + 128) * v_stride]);
        const float v5 = __half2float(vp[size_t(j + 160) * v_stride]);
        const float v6 = __half2float(vp[size_t(j + 192) * v_stride]);
        const float v7 = __half2float(vp[size_t(j + 224) * v_stride]);
        const float* sh = s_base + size_t(j);
        const float s0 = sh[0];
        const float s1 = sh[32];
        const float s2 = sh[64];
        const float s3 = sh[96];
        const float s4 = sh[128];
        const float s5 = sh[160];
        const float s6 = sh[192];
        const float s7 = sh[224];
        acc += s0 * v0;
        acc += s1 * v1;
        acc += s2 * v2;
        acc += s3 * v3;
        acc += s4 * v4;
        acc += s5 * v5;
        acc += s6 * v6;
        acc += s7 * v7;
    }
    for (; j + 96 < span; j += 128) {
        const float v0 = __half2float(vp[size_t(j + 0) * v_stride]);
        const float v1 = __half2float(vp[size_t(j + 32) * v_stride]);
        const float v2 = __half2float(vp[size_t(j + 64) * v_stride]);
        const float v3 = __half2float(vp[size_t(j + 96) * v_stride]);
        const float* sh = s_base + size_t(j);
        const float s0 = sh[0];
        const float s1 = sh[32];
        const float s2 = sh[64];
        const float s3 = sh[96];
        acc += s0 * v0;
        acc += s1 * v1;
        acc += s2 * v2;
        acc += s3 * v3;
    }
    for (; j < span; j += 32) {
        acc += s_base[size_t(j)] * __half2float(vp[size_t(j) * v_stride]);
    }
    partial[((size_t(tok) * n_head + g * per + h0) * 32u + size_t(s)) * kAvsDim + d] = acc;
}

// === HERD_ROCM_ATTN_VALUE_SPLIT (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/musa_sym_tp3.hip:5332) ===
template <int PER, int SHARES_PER_CTA>
__global__ void __launch_bounds__(SHARES_PER_CTA * 32)
herd_attn_value_s32_splitx_u4_0ulp_kernel(const float* __restrict__ score,
                                          const half* __restrict__ vcache,
                                          float* __restrict__ partial,
                                          int n_keys, int n_head, int kv_heads,
                                          long long pos,
                                          const long long* __restrict__ at) {
    // Full PER-head vcache reuse + split 32 shares across 32/SHARES_PER_CTA CTAs.
    // Strict j = s, s+32, s+64, s+96 order with 4-deep unroll MLP -> 0-ULP!
    const int lane = int(threadIdx.x) & 31;
    const int s = int(blockIdx.y) * SHARES_PER_CTA + (int(threadIdx.x) >> 5);
    const int d_tile = int(blockIdx.x) & 7;
    const int g = int(blockIdx.x) >> 3;
    const int d = d_tile * 32 + lane;
    const int tok = int(blockIdx.z);
    const long long p = at ? *at : pos;
    const int span = int(p + tok + 1);
    const size_t v_stride = size_t(kv_heads) * kAvsDim;
    const half* vp = vcache + size_t(g) * kAvsDim + d;
    const float* s_base = score + (size_t(tok) * n_head + g * PER) * n_keys;
    float acc[PER];
#pragma unroll
    for (int h = 0; h < PER; ++h) acc[h] = 0.0f;
    int j = s;
    for (; j + 96 < span; j += 128) {
        const float v0 = __half2float(vp[size_t(j + 0) * v_stride]);
        const float v1 = __half2float(vp[size_t(j + 32) * v_stride]);
        const float v2 = __half2float(vp[size_t(j + 64) * v_stride]);
        const float v3 = __half2float(vp[size_t(j + 96) * v_stride]);
#pragma unroll
        for (int h = 0; h < PER; ++h) {
            const float* sh = s_base + size_t(h) * n_keys + size_t(j);
            const float s0 = sh[0];
            const float s1 = sh[32];
            const float s2 = sh[64];
            const float s3 = sh[96];
            acc[h] += s0 * v0;
            acc[h] += s1 * v1;
            acc[h] += s2 * v2;
            acc[h] += s3 * v3;
        }
    }
    for (; j < span; j += 32) {
        const float v = __half2float(vp[size_t(j) * v_stride]);
#pragma unroll
        for (int h = 0; h < PER; ++h) acc[h] += s_base[size_t(h) * n_keys + size_t(j)] * v;
    }
#pragma unroll
    for (int h = 0; h < PER; ++h) {
        partial[((size_t(tok) * n_head + g * PER + h) * 32u + size_t(s)) * kAvsDim + d] = acc[h];
    }
}

// === HERD_ROCM_ATTN_VALUE_SPLIT (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/musa_sym_tp3.hip:5346) ===
__global__ void __launch_bounds__(256)
herd_attn_value_join_d256_kernel(const float* __restrict__ partial,
                                 float* __restrict__ out,
                                 int n_head, int parts) {
    const int h = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int d = int(threadIdx.x);
    const float* base = partial + (size_t(t) * n_head + h) * parts * kAvsDim + d;
    float sum = 0.0f;
    for (int p = 0; p < parts; ++p) sum += base[size_t(p) * kAvsDim];
    out[(size_t(t) * n_head + h) * kAvsDim + d] = sum;
}

// === HERD_ROCM_ATTN_VALUE_SPLIT / HERD_ROCM_ATTN_SCORE_SPLIT / HERD_ROCM_ATTN_SCORE_SM_OPT (MAKE_UNCONDITIONAL_VAL / STRIP_LOSER_OFF / MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/musa_sym_tp3.hip:5347) ===
bool herd_rocm_try_attn_value_split(const float* q, const uint16_t* kcache, const uint16_t* vcache,
                                    int64_t pos, int rows, float* score, int chunk, float* out,
                                    int dim, int n_head, int kv_heads, float scale, void* stream,
                                    int window, int ring, bool whole, const long long* at, int room,
                                    size_t score_floats, const float* sinks, float* ml_out) {
    if (!avs_enabled()) return false;
    if (!score || chunk < 1 || rows > chunk) return false;
    if (dim != kAvsDim || window != 0 || ring != 0 || whole || sinks || ml_out) return false;
    if (rows < 1 || rows > kAvsMaxRows || kv_heads < 1 || n_head < 1 || n_head > kAvsMaxHeads) return false;
    if (n_head % kv_heads != 0) return false;
    const int per = n_head / kv_heads;
    if (per != 2 && per != 4 && per != 6 && per != 8) return false;
    const int keys = int(at ? room : (pos + rows));
    if (keys <= 0) return false;
    if (score_floats > 0 && size_t(rows) * size_t(n_head) * size_t(keys) > score_floats) return false;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return false;
    hipStream_t st = static_cast<hipStream_t>(stream);
    float* partial = avs_get_partial(dev, st);
    if (!partial) return false;
    const int parts = (keys >= 1024) ? 8 : ((keys >= 512) ? 4 : 2);
    static bool logged[kAvsMaxDevs]{};
    if (dev >= 0 && dev < kAvsMaxDevs && !logged[dev]) {
        logged[dev] = true;
        std::fprintf(stderr, "[avs] ACTIVE dev=%d keys=%d parts=%d kv_heads=%d per=%d rows=%d\n",
                     dev, keys, parts, kv_heads, per, rows);
    }
    const int chunk_k = (keys + parts - 1) / parts;
    const int sc_units = keys * kv_heads;
    const int sc_blocks = (sc_units + 7) / 8;
    if (avs_mode() == 7 || avs_mode() == 8) {
        herd_attn_score_d256_0ulp_kernel<<<sc_blocks, 256, 0, st>>>(
            q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, per, (long long)pos, rows, scale, at);
        herd_attn_softmax_d256_0ulp_kernel<<<dim3(n_head, rows), 256, 0, st>>>(
            score, keys, n_head, (long long)pos, rows, at);
        if (avs_mode() == 7) {
            const dim3 vg7(kv_heads * 8, 16, rows);
            if (per == 2) herd_attn_value_s32_splitx_u4_0ulp_kernel<2, 2><<<vg7, 64, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, at);
            else if (per == 4) herd_attn_value_s32_splitx_u4_0ulp_kernel<4, 2><<<vg7, 64, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, at);
            else if (per == 6) herd_attn_value_s32_splitx_u4_0ulp_kernel<6, 2><<<vg7, 64, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, at);
            else herd_attn_value_s32_splitx_u4_0ulp_kernel<8, 2><<<vg7, 64, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, at);
        } else {
            const dim3 vg8(kv_heads * 8, 32, rows);
            if (per == 2) herd_attn_value_s32_splitx_u4_0ulp_kernel<2, 1><<<vg8, 32, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, at);
            else if (per == 4) herd_attn_value_s32_splitx_u4_0ulp_kernel<4, 1><<<vg8, 32, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, at);
            else if (per == 6) herd_attn_value_s32_splitx_u4_0ulp_kernel<6, 1><<<vg8, 32, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, at);
            else herd_attn_value_s32_splitx_u4_0ulp_kernel<8, 1><<<vg8, 32, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, at);
        }
        herd_attn_value_join32_0ulp_kernel<<<dim3(n_head, rows), 256, 0, st>>>(partial, out, n_head);
        return true;
    }
    if (avs_mode() == 5 || avs_mode() == 6) {
        herd_attn_score_d256_0ulp_kernel<<<sc_blocks, 256, 0, st>>>(
            q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, per, (long long)pos, rows, scale, at);
        herd_attn_softmax_d256_0ulp_kernel<<<dim3(n_head, rows), 256, 0, st>>>(
            score, keys, n_head, (long long)pos, rows, at);
        const dim3 vg5(kv_heads * 8 * per, 8, rows);
        if (avs_mode() == 5) {
            herd_attn_value_s32_hsplit_u4_0ulp_kernel<1><<<vg5, 128, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, per, (long long)pos, at);
        } else {
            herd_attn_value_s32_h1_u8_0ulp_kernel<<<vg5, 128, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, per, (long long)pos, at);
        }
        herd_attn_value_join32_0ulp_kernel<<<dim3(n_head, rows), 256, 0, st>>>(partial, out, n_head);
        return true;
    }
    if (avs_mode() == 4) {
        if (avs_score_sm_opt()) {
            const int smode = avs_score_split();
            if (smode == 1) {
                const int k_groups = (keys + 3) >> 2;
                const int sc4_blocks = (k_groups * kv_heads + 3) / 4;
                if (per == 2) herd_attn_score_d256_k4_0ulp_kernel<2><<<sc4_blocks, 128, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
                else if (per == 4) herd_attn_score_d256_k4_0ulp_kernel<4><<<sc4_blocks, 128, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
                else if (per == 6) herd_attn_score_d256_k4_0ulp_kernel<6><<<sc4_blocks, 128, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
                else herd_attn_score_d256_k4_0ulp_kernel<8><<<sc4_blocks, 128, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
            } else if (smode == 2) {
                const int k_groups = (keys + 1) >> 1;
                const int sc2_blocks = (k_groups * kv_heads + 3) / 4;
                if (per == 2) herd_attn_score_d256_k2_0ulp_kernel<2, 128><<<sc2_blocks, 128, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
                else if (per == 4) herd_attn_score_d256_k2_0ulp_kernel<4, 128><<<sc2_blocks, 128, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
                else if (per == 6) herd_attn_score_d256_k2_0ulp_kernel<6, 128><<<sc2_blocks, 128, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
                else herd_attn_score_d256_k2_0ulp_kernel<8, 128><<<sc2_blocks, 128, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
            } else if (smode == 3) {
                const int k_groups = (keys + 1) >> 1;
                const int sc2_blocks = (k_groups * kv_heads + 7) / 8;
                if (per == 2) herd_attn_score_d256_k2_0ulp_kernel<2, 256><<<sc2_blocks, 256, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
                else if (per == 4) herd_attn_score_d256_k2_0ulp_kernel<4, 256><<<sc2_blocks, 256, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
                else if (per == 6) herd_attn_score_d256_k2_0ulp_kernel<6, 256><<<sc2_blocks, 256, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
                else herd_attn_score_d256_k2_0ulp_kernel<8, 256><<<sc2_blocks, 256, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
            } else {
                const int k_groups = (keys + 3) >> 2;
                const int sc4_blocks = (k_groups * kv_heads + 7) / 8;
                if (per == 2) herd_attn_score_d256_k4_0ulp_kernel<2><<<sc4_blocks, 256, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
                else if (per == 4) herd_attn_score_d256_k4_0ulp_kernel<4><<<sc4_blocks, 256, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
                else if (per == 6) herd_attn_score_d256_k4_0ulp_kernel<6><<<sc4_blocks, 256, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
                else herd_attn_score_d256_k4_0ulp_kernel<8><<<sc4_blocks, 256, 0, st>>>(q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, (long long)pos, rows, scale, at);
            }
            herd_attn_softmax_d256_reg8_0ulp_kernel<<<dim3(n_head, rows), 256, 0, st>>>(
                score, keys, n_head, (long long)pos, rows, at);
        } else {
            herd_attn_score_d256_0ulp_kernel<<<sc_blocks, 256, 0, st>>>(
                q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, per, (long long)pos, rows, scale, at);
            herd_attn_softmax_d256_0ulp_kernel<<<dim3(n_head, rows), 256, 0, st>>>(
                score, keys, n_head, (long long)pos, rows, at);
        }
        const int hp = (per % 3 == 0) ? 3 : ((per % 2 == 0) ? 2 : 1);
        const dim3 vg4(kv_heads * 8 * (per / hp), 8, rows);
        if (hp == 3) {
            herd_attn_value_s32_hsplit_u4_0ulp_kernel<3><<<vg4, 128, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, per, (long long)pos, at);
        } else if (hp == 2) {
            herd_attn_value_s32_hsplit_u4_0ulp_kernel<2><<<vg4, 128, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, per, (long long)pos, at);
        } else {
            herd_attn_value_s32_hsplit_u4_0ulp_kernel<1><<<vg4, 128, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, per, (long long)pos, at);
        }
        herd_attn_value_join32_0ulp_kernel<<<dim3(n_head, rows), 256, 0, st>>>(partial, out, n_head);
        return true;
    }
    if (avs_mode() == 3) {
        herd_attn_score_d256_0ulp_kernel<<<sc_blocks, 256, 0, st>>>(
            q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, per, (long long)pos, rows, scale, at);
        herd_attn_softmax_d256_0ulp_kernel<<<dim3(n_head, rows), 256, 0, st>>>(
            score, keys, n_head, (long long)pos, rows, at);
        const dim3 vg3(kv_heads * 8, 8, rows);
        if (per == 2) {
            herd_attn_value_s32_split_0ulp_kernel<2><<<vg3, 128, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, at);
        } else if (per == 4) {
            herd_attn_value_s32_split_0ulp_kernel<4><<<vg3, 128, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, at);
        } else if (per == 6) {
            herd_attn_value_s32_split_0ulp_kernel<6><<<vg3, 128, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, at);
        } else {
            herd_attn_value_s32_split_0ulp_kernel<8><<<vg3, 128, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, at);
        }
        herd_attn_value_join32_0ulp_kernel<<<dim3(n_head, rows), 256, 0, st>>>(partial, out, n_head);
        return true;
    }
    herd_attn_score_d256_kernel<<<sc_blocks, 256, 0, st>>>(
        q, reinterpret_cast<const half*>(kcache), score, keys, n_head, kv_heads, per, (long long)pos, rows, scale, at);
    herd_attn_softmax_d256_kernel<<<dim3(n_head, rows), 256, 0, st>>>(
        score, keys, n_head, (long long)pos, rows, at);
    const dim3 vg(kv_heads * 8, parts, rows);
    if (per == 2) {
        herd_attn_value_split_d256_kernel<2><<<vg, 256, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, rows, parts, chunk_k, at);
    } else if (per == 4) {
        herd_attn_value_split_d256_kernel<4><<<vg, 256, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, rows, parts, chunk_k, at);
    } else if (per == 6) {
        herd_attn_value_split_d256_kernel<6><<<vg, 256, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, rows, parts, chunk_k, at);
    } else {
        herd_attn_value_split_d256_kernel<8><<<vg, 256, 0, st>>>(score, reinterpret_cast<const half*>(vcache), partial, keys, n_head, kv_heads, (long long)pos, rows, parts, chunk_k, at);
    }
    herd_attn_value_join_d256_kernel<<<dim3(n_head, rows), 256, 0, st>>>(partial, out, n_head, parts);
    return true;
}

// === HERD_MUSA_DFLASH2_DIR (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:11) ===
#if defined(__MUSA_BUILD__)
#include "musa_fast_dflash2.hpp"
#endif

// === HERD_MUSA_TP2_DENSE (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:70) ===
#if defined(__MUSA_BUILD__)
#include "musa_tp2.hpp"
#endif

// === HERD_MUSA_DFLASH2_DIR (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:912) ===
#if defined(__MUSA_BUILD__)
void (*original_q4_on_read_done)(Qwen4*, int64_t, int) = nullptr;
void (*original_q4_on_eval_done)(Qwen4*, int64_t, int) = nullptr;
void (*original_q4_begin_step)(Qwen4*, const int32_t*, int) = nullptr;
void (*original_q4_guess_block)(Qwen4*, int32_t) = nullptr;
void (*original_q4_on_reset)(Qwen4*) = nullptr;
void (*original_q4_layer_tail)(Qwen4*, Layer&, int, int) = nullptr;
void (*original_q4_on_copy_seq)(Qwen4*, int, int) = nullptr;
#endif

// Wave X17-A: Lightweight forward descriptors for cross-card DFlash-2 GPU0 tap capture.
struct MusaDf2G0TapDesc {
    const float* d_cur = nullptr;
    const int* g0_slot_ids = nullptr;
    int g0_n_taps = 0;
};
#if defined(__MUSA_BUILD__)
bool musa_df2_g0_is_tap_layer(const Engine* e0, int il) noexcept;
bool musa_df2_g0_tap_desc(const Engine* e0, MusaDf2G0TapDesc& out) noexcept;
bool musa_df2_g1_tap_desc(const Engine* e1, MusaDf2G0TapDesc& out) noexcept;
extern std::atomic<int> g_df2_attn_tap_count;
void musa_df2_maybe_capture_attn_tap(Qwen4* e, const Qwen4::GrWeights& w, const float* out_mixed, int n) noexcept;
void musa_df2_note_g1_scattered(const Engine* e1) noexcept;
#else
inline bool musa_df2_g0_is_tap_layer(const Engine*, int) noexcept { return false; }
inline bool musa_df2_g0_tap_desc(const Engine*, MusaDf2G0TapDesc&) noexcept { return false; }
inline bool musa_df2_g1_tap_desc(const Engine*, MusaDf2G0TapDesc&) noexcept { return false; }
inline void musa_df2_maybe_capture_attn_tap(Qwen4*, const Qwen4::GrWeights&, const float*, int) noexcept {}
inline void musa_df2_note_g1_scattered(const Engine*) noexcept {}
#endif

// === HERD_MUSA_SYM_EP2 / HERD_MUSA_TP2_DENSE (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:1377) ===
#if defined(__MUSA_BUILD__)
    if (e && rows >= 1 && e->all_cached() && !dump_blocks_imma(e) && e->rl_ && e->xn_ && e->h_ && e->d_ && e->fo_) {
        int sym_owner = -1;
        if (const auto* syme = gm::sym_ep2_lookup(e, index, &sym_owner)) {
            if (first && *first) (*first)();
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            const int k_half = std::max(1, e->n_used_ / 2);
            const int max_chunk = std::max(1, std::min(8, e->card_rows() / k_half));
            if (ds && ds_bytes >= (size_t(1) << 20)) {
                constexpr size_t kHalf = size_t(512) << 10;
                uint8_t* x_sc = static_cast<uint8_t*>(ds);
                uint8_t* h_sc = x_sc + kHalf;
                bool ok = true;
                for (int at = 0; at < rows; at += max_chunk) {
                    const int m = std::min(max_chunk, rows - at);
                    if (!gm::sym_ep2_moe_decode(
                            *syme, sym_owner, index, e->rl_ + size_t(at) * size_t(e->n_expert_),
                            e->xn_ + size_t(at) * size_t(e->n_embd_), e->h_, e->d_,
                            e->fo_ + size_t(at) * size_t(e->n_embd_),
                            x_sc, kHalf, h_sc, ds_bytes - kHalf,
                            m, e->n_used_, e->clamp_exp_[size_t(index)], e->st_)) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    e->stats_.gpu_experts += int64_t(rows) * int64_t(e->n_used_);
                    return false;
                }
            }
        }
        if (const auto* tp2e = gm::tp2_lookup_experts(e, index)) {
            if (first && *first) (*first)();
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            const int k_half = std::max(1, e->n_used_ / 2);
            const int max_chunk = std::max(1, std::min(8, e->card_rows() / k_half));
            if (ds && ds_bytes >= (size_t(1) << 20)) {
                constexpr size_t kHalf = size_t(512) << 10;
                uint8_t* x_sc = static_cast<uint8_t*>(ds);
                uint8_t* h_sc = x_sc + kHalf;
                bool ok = true;
                for (int at = 0; at < rows; at += max_chunk) {
                    const int m = std::min(max_chunk, rows - at);
                    if (!gm::tp2_moe_decode_balanced(
                            *tp2e, index, e->rl_ + size_t(at) * size_t(e->n_expert_),
                            e->xn_ + size_t(at) * size_t(e->n_embd_), e->h_, e->d_,
                            e->fo_ + size_t(at) * size_t(e->n_embd_),
                            x_sc, kHalf, h_sc, ds_bytes - kHalf,
                            m, e->n_used_, e->clamp_exp_[size_t(index)], e->st_)) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    e->stats_.gpu_experts += int64_t(rows) * int64_t(e->n_used_);
                    return false;
                }
            }
        }
    }
#endif

// === HERD_MUSA_SYM_EP2 / HERD_MUSA_TP2_DENSE (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:1654) ===
#if defined(__MUSA_BUILD__)
    if (e && rows >= 1 && e->all_cached() && !e->prompt_lent_ && !e->work_lent_ && !dump_blocks_imma(e) &&
        e->rl_ && e->mq_ && e->mq2_ && e->tab_ && e->hx_ && e->dx_) {
        int sym_owner = -1;
        if (const auto* syme = gm::sym_ep2_lookup(e, index, &sym_owner)) {
            e->router_scores(layer, rows);
            e->moe_shared(layer, index, rows);
            const size_t cap = size_t(e->rows_) * size_t(e->n_used_);
            const size_t mq_bytes = Mmq::q8_bytes(int64_t(cap), e->n_embd_);
            const size_t mq2_bytes = Mmq::q8_bytes(int64_t(cap), e->n_ff_exp_);
            const size_t tab_ints = 2u * cap + size_t(e->n_expert_) + 1u;
            if (gm::sym_ep2_moe_prefill(*syme, sym_owner, index, e->rl_, e->xn_, e->hx_, e->dx_, e->fo_,
                                        e->mq_, mq_bytes, e->mq2_, mq2_bytes,
                                        e->tab_, tab_ints, rows, e->n_used_,
                                        e->clamp_exp_[size_t(index)], e->st_)) {
                return;
            }
        }
        if (const auto* tp2e = gm::tp2_lookup_experts(e, index)) {
            e->router_scores(layer, rows);
            e->moe_shared(layer, index, rows);
            const size_t cap = size_t(e->rows_) * size_t(e->n_used_);
            const size_t mq_bytes = Mmq::q8_bytes(int64_t(cap), e->n_embd_);
            const size_t mq2_bytes = Mmq::q8_bytes(int64_t(cap), e->n_ff_exp_);
            const size_t tab_ints = 2u * cap + size_t(e->n_expert_) + 1u;
            if (gm::tp2_moe_prefill_balanced(*tp2e, index, e->rl_, e->xn_, e->hx_, e->dx_, e->fo_,
                                             e->mq_, mq_bytes, e->mq2_, mq2_bytes,
                                             e->tab_, tab_ints, rows, e->n_used_,
                                             e->clamp_exp_[size_t(index)], e->st_)) {
                return;
            }
        }
    }
#endif

// === HERD_MUSA_TP2_DENSE (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:2883) ===
#if defined(__MUSA_BUILD__)
        gm::tp2_clear_dense_range(e->dense_, e->dense_bytes_);
#endif

// === HERD_MUSA_TP2_DENSE / HERD_MUSA_TP2_DENSE_MIN_MIB (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:2987) ===
#if defined(__MUSA_BUILD__)
    // Wave E (TP=2): Optional Column-Parallel split for large dense projections across GPU0 & GPU1.
    // Default OFF (HERD_MUSA_TP2_DENSE=1 to opt in): keeping dense projections local on GPU0 preserves
    // fused q4_lin_mixed/lin_pair kernels, avoids 160x BAR2 P2P syncs/token, cuts MUSA Graph size in half,
    // and frees +1 GiB on GPU1 so Balanced 40/40 ALL-U4 EP=2 + Tik-Tok runs at peak speed with 0 OOM.
    static const bool tp2_dense_on = [] {
        const char* v = std::getenv("HERD_MUSA_TP2_DENSE");
        return v && v[0] == '1';
    }();
    static const size_t tp2_dense_min_bytes = [] {
        const char* v = std::getenv("HERD_MUSA_TP2_DENSE_MIN_MIB");
        const int mib = (v && std::atoi(v) >= 1) ? std::atoi(v) : 4;
        return size_t(mib) << 20;
    }();
    const size_t full_repack_bytes = u3_candidate ? gm::imma_u3_bytes(int(n_in), n_out_pad)
                                                  : (use_u4 ? gm::imma_u4_bytes(int(n_in), n_out_pad)
                                                            : gm::imma_u8_bytes(int(n_in), n_out_pad));
    const bool use_tp2 = tp2_dense_on && gm::tp2_enabled_by_env() && !e->split_ && e->device_ == 0 &&
                         !u3_candidate &&
                         (n_out_pad == int(n_out)) &&
                         (n_out >= 2048) && ((n_out & 127) == 0) && ((n_in & 63) == 0) &&
                         (n_in <= 4096) && (n_out <= 16384) &&
                         (full_repack_bytes >= tp2_dense_min_bytes) &&
                         gm::tp2_init_runtime();
#else
    constexpr bool use_tp2 = false;
#endif

// === HERD_MUSA_TP2_DENSE (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:3217) ===
#if defined(__MUSA_BUILD__)
    if (use_tp2) {
        std::vector<uint8_t> packed_hi;
        pack_slice(local_rows, local_rows, packed_hi);
        const size_t sc_off = use_u4 ? gm::imma_u4_scales_off(int(n_in), local_rows)
                                     : gm::imma_u8_scales_off(int(n_in), local_rows);
        const size_t ws_off = use_u4 ? gm::imma_u4_wsums_off(int(n_in), local_rows)
                                     : gm::imma_u8_wsums_off(int(n_in), local_rows);
        if (!gm::tp2_upload_dense_peer(dst_dev, packed_hi.data(), out, int(n_in), int(n_out),
                                       sc_off, ws_off, use_u4, t->type)) {
            throw std::runtime_error("musa_upload_as: tp2_upload_dense_peer failed for " + t->name);
        }
    } else
#endif

// === HERD_MUSA_SYM_EP2 / HERD_MUSA_TP2_NEXP0 (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:3762) ===
#if defined(__MUSA_BUILD__)
    // Wave E-Sym Plan B (HERD_MUSA_SYM_EP2=1 with --layer-split):
    // Dense/KV/GDN stay strictly PP-split 20+20 (zero mirror, saves ~2 GiB/card!), while all 40
    // MoE layers' 256 U4 experts are split 1:1 symmetrically (128 on GPU0 + 128 on GPU1 = 7.8 GiB/card).
    // Both cards finish with 4.4-4.7 GiB free, 40/40 ALL-U4, and zero single-stream MoE idle!
    if (e->split_ && gm::sym_ep2_enabled_by_env() && (n_exp % 2 == 0) &&
        (e->device_ == 0 || e->device_ == 1) && gm::sym_pp_init_runtime(/*with_ep2=*/true) &&
        gm::sym_ep2_is_ready()) {
        struct SymEp2Pairing {
            Engine* e0 = nullptr;
            std::vector<void*> h_slots0;
            size_t e0_at = 0;
            size_t total_per_card = 0;
            uint64_t mask0 = 0;
        };
        static SymEp2Pairing pair_state{};

        const int n_half = n_exp / 2;
        const int total_layers = e->n_layer_;
        const size_t total_per_card = size_t(total_layers) * size_t(n_half) * u4_slot_bytes;

        auto dequant_mat = [](uint32_t tp, const uint8_t* src, size_t row_bytes, float* dst, int ni, int no) {
            for (int r = 0; r < no; ++r) {
                const uint8_t* rs = src + size_t(r) * row_bytes;
                float* rd = dst + size_t(r) * size_t(ni);
                if (tp == ggml_f32) {
                    std::memcpy(rd, rs, size_t(ni) * sizeof(float));
                } else if (tp == ggml_bf16) {
                    const auto* h = reinterpret_cast<const uint16_t*>(rs);
                    for (int j = 0; j < ni; ++j) {
                        uint32_t bits = uint32_t(h[j]) << 16;
                        float v = 0.0f;
                        std::memcpy(&v, &bits, sizeof(float));
                        rd[j] = v;
                    }
                } else if (!strata::quant::dequant_row(static_cast<strata::quant::Type>(tp), rs, rd, ni)) {
                    std::memset(rd, 0, size_t(ni) * sizeof(float));
                }
            }
        };

        auto pack_half_to_dev = [&](Engine* src_eng, int target_dev, uint8_t* dev_base, size_t& dev_at,
                                    int global_start, int count_total, std::vector<void*>& slot_table,
                                    bool fill_owner_slots) {
            const unsigned hw_threads = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
            constexpr int kBatch = 32;
            std::vector<uint8_t> host_batch(size_t(kBatch) * u4_slot_bytes);
            const size_t max_mat_floats = size_t(n_embd) * size_t(n_ff);
            int prev_dev = 0;
            cudaGetDevice(&prev_dev);

            for (int il = 0; il < int(src_eng->layers_.size()); ++il) {
                Layer& L = src_eng->layers_[size_t(il)];
                if (!L.moe) continue;
                const size_t g_row_b = L.gu_bytes / size_t(n_ff);
                const size_t u_row_b = L.u_bytes / size_t(n_ff);
                const size_t d_row_b = L.d_bytes / size_t(n_embd);
                for (int off = 0; off < count_total; off += kBatch) {
                    const int cnt = std::min(kBatch, count_total - off);
                    const unsigned n_thr = std::min(hw_threads, unsigned(cnt));
                    auto worker = [&](unsigned tid) {
                        std::vector<float> tmp(max_mat_floats);
                        for (int j = int(tid); j < cnt; j += int(n_thr)) {
                            const size_t ei = size_t(global_start + off + j);
                            uint8_t* dst = host_batch.data() + size_t(j) * u4_slot_bytes;
                            dequant_mat(L.gu_type, L.exp_gate + ei * L.gu_stride, g_row_b, tmp.data(), n_embd, n_ff);
                            gm::imma_pack_u4_rows(tmp.data(), dst, n_embd, n_ff, 0, n_ff);
                            dequant_mat(L.u_type, L.exp_up + ei * L.u_stride, u_row_b, tmp.data(), n_embd, n_ff);
                            gm::imma_pack_u4_rows(tmp.data(), dst + gate_bytes, n_embd, n_ff, 0, n_ff);
                            dequant_mat(L.d_type, L.exp_down + ei * L.d_bytes, d_row_b, tmp.data(), n_ff, n_embd);
                            gm::imma_pack_u4_rows(tmp.data(), dst + gate_bytes + up_bytes, n_ff, n_embd, 0, n_embd);
                        }
                    };
                    if (n_thr <= 1) worker(0);
                    else {
                        std::vector<std::thread> pool;
                        pool.reserve(n_thr);
                        for (unsigned ti = 0; ti < n_thr; ++ti) pool.emplace_back(worker, ti);
                        for (auto& th : pool) th.join();
                    }

                    const size_t copy_bytes = size_t(cnt) * u4_slot_bytes;
                    uint8_t* dev_dst = dev_base + dev_at;
                    cudaSetDevice(target_dev);
                    if (const auto err = upload_pinned_h2d(dev_dst, host_batch.data(), copy_bytes);
                        err != cudaSuccess) {
                        cudaSetDevice(prev_dev);
                        throw std::runtime_error(std::string("sym_ep2 cudaMemcpy failed: ") + cudaGetErrorString(err));
                    }
                    cudaSetDevice(prev_dev);
                    for (int j = 0; j < cnt; ++j) {
                        const int local_idx = off + j;
                        const int global_idx = global_start + local_idx;
                        uint8_t* p = dev_dst + size_t(j) * u4_slot_bytes;
                        slot_table[size_t(il) * size_t(n_half) + size_t(local_idx)] = p;
                        if (fill_owner_slots) L.slot[size_t(global_idx)] = p;
                    }
                    dev_at += copy_bytes;
                }
            }
        };

        size_t free_cur = 0, tot_cur = 0;
        const bool ok_mem = (cudaMemGetInfo(&free_cur, &tot_cur) == cudaSuccess);
        const size_t min_sym_margin = size_t(2800) << 20;
        if (ok_mem && free_cur > total_per_card + min_sym_margin + own_scratch_bytes + 256u) {
            e->reserve_mib_ = 2800;
            e->exp_ = static_cast<uint8_t*>(e->dmalloc(total_per_card + own_scratch_bytes + 256u, "the sym-EP2 expert cache"));
            if (cudaMemset(e->exp_, 0, total_per_card + own_scratch_bytes + 256u) != cudaSuccess) {
                throw std::runtime_error("musa_fill_expert_cache(sym-ep2): cudaMemset failed");
            }
            if (need_own_scratch) {
                gm::imma_register_decode_scratch(e, e->exp_ + total_per_card, own_scratch_bytes);
            }
            e->exp_at_ = 0;
            e->slot_max_ = u4_slot_bytes;
            e->n_trade_ = 1;

            if (e->device_ == 0) {
                pair_state.e0 = e;
                pair_state.h_slots0.assign(size_t(total_layers) * size_t(n_half), nullptr);
                pair_state.e0_at = 0;
                pair_state.total_per_card = total_per_card;
                pair_state.mask0 = layer_mask;
                // Pack e0's layers [lo0..hi0) experts [0..n_half) onto GPU0 immediately.
                pack_half_to_dev(e, 0, e->exp_, pair_state.e0_at, 0, n_half, pair_state.h_slots0, true);
                e->exp_at_ = total_per_card;
                for (int il = 0; il < int(e->layers_.size()); ++il) {
                    Layer& L = e->layers_[size_t(il)];
                    if (!L.moe) continue;
                    L.slot_bytes = u4_slot_bytes;
                    L.trade = 0;
                    L.card = 1;
                    // Mark remote half slots non-null temporarily so Engine::load() keeps outside_bytes_ == 0
                    // (overwritten with exact GPU1 slot pointers once e1 finishes pairing below).
                    for (int j = n_half; j < n_exp; ++j) L.slot[size_t(j)] = e->exp_;
                }
                e->cached_ = moe_layers * n_exp;
                e->full_bytes_ = total_per_card;
                e->full_cached_ = e->cached_;
                e->freeze_experts_asked_ = true;
                e->freeze_experts_ = true;
                e->stage_trims_ = false;
                e->stage_wide_ = 0;
                e->stage_narrow_ = 0;
                e->stage_bytes_ = 0;
                size_t free_after0 = 0, tot_after0 = 0;
                (void)cudaMemGetInfo(&free_after0, &tot_after0);
                std::fprintf(stderr,
                             "[herd-sym-ep2] dev=0 staged %d local layers x %d experts (%zu MiB arena; real free=%zu MiB)\n",
                             moe_layers, n_half, total_per_card >> 20, free_after0 >> 20);
                return;
            } else if (e->device_ == 1 && pair_state.e0) {
                Engine* e0 = pair_state.e0;
                std::vector<void*> h_slots1(size_t(total_layers) * size_t(n_half), nullptr);
                size_t e1_at = 0;
                // 1. Pack e0's layers [lo0..hi0) experts [n_half..n_exp) onto GPU1 (updates e0's remote L.slot).
                pack_half_to_dev(e0, 1, e->exp_, e1_at, n_half, n_half, h_slots1, true);
                // 2. Pack e1's layers [lo1..hi1) experts [0..n_half) onto GPU0 (into e0->exp_!).
                pack_half_to_dev(e, 0, e0->exp_, pair_state.e0_at, 0, n_half, pair_state.h_slots0, true);
                // 3. Pack e1's layers [lo1..hi1) experts [n_half..n_exp) onto GPU1 (into e->exp_!).
                pack_half_to_dev(e, 1, e->exp_, e1_at, n_half, n_half, h_slots1, true);

                e->exp_at_ = total_per_card;
                for (int il = 0; il < int(e->layers_.size()); ++il) {
                    Layer& L = e->layers_[size_t(il)];
                    if (!L.moe) continue;
                    L.slot_bytes = u4_slot_bytes;
                    L.trade = 0;
                    L.card = 1;
                }
                e->cached_ = moe_layers * n_exp;
                e->full_bytes_ = total_per_card;
                e->full_cached_ = e->cached_;
                e->freeze_experts_asked_ = true;
                e->freeze_experts_ = true;
                e->stage_trims_ = false;
                e->stage_wide_ = 0;
                e->stage_narrow_ = 0;
                e->stage_bytes_ = 0;

                gm::SymEp2Context sctx{};
                sctx.engine0 = e0;
                sctx.engine1 = e;
                sctx.n_embd = n_embd;
                sctx.n_ff = n_ff;
                sctx.n_expert_total = n_exp;
                sctx.n_expert_half = n_half;
                sctx.n_layers = total_layers;
                sctx.gate_off = 0;
                sctx.up_off = gate_bytes;
                sctx.down_off = gate_bytes + up_bytes;
                sctx.gu_scales_off = gm::imma_u4_scales_off(n_embd, n_ff);
                sctx.gu_wsums_off = gm::imma_u4_wsums_off(n_embd, n_ff);
                sctx.d_scales_off = gm::imma_u4_scales_off(n_ff, n_embd);
                sctx.d_wsums_off = gm::imma_u4_wsums_off(n_ff, n_embd);
                sctx.slot_bytes = u4_slot_bytes;
                sctx.layer_mask = pair_state.mask0 | layer_mask;
                if (!gm::sym_ep2_register(sctx, pair_state.h_slots0.data(), pair_state.h_slots0.size(),
                                          h_slots1.data(), h_slots1.size())) {
                    throw std::runtime_error("musa_fill_expert_cache(sym-ep2): sym_ep2_register failed");
                }
                size_t free0_real = 0, tot0_real = 0, free1_real = 0, tot1_real = 0;
                cudaSetDevice(0);
                (void)cudaMemGetInfo(&free0_real, &tot0_real);
                cudaSetDevice(1);
                (void)cudaMemGetInfo(&free1_real, &tot1_real);
                std::fprintf(stderr,
                             "[herd-sym-ep2] READY 1:1 SYMMETRIC: 20/20 PP-Dense + %d/40 ALL-U4 layers x "
                             "(%d GPU0 + %d GPU1) experts (%zu MiB/card, zero duplicate; "
                             "real free GPU0=%zu MiB, GPU1=%zu MiB)\n",
                             __builtin_popcountll(sctx.layer_mask), n_half, n_half, total_per_card >> 20,
                             free0_real >> 20, free1_real >> 20);
                pair_state = {};
                return;
            }
        } else {
            std::fprintf(stderr, "[herd-sym-ep2] VRAM check failed on dev=%d (free=%zu MiB, need=%zu MiB); falling back to PP U4\n",
                         e->device_, free_cur >> 20, (total_per_card + min_sym_margin) >> 20);
        }
    }

    // Wave E (TP=2 + EP=2): VRAM-balanced expert storage (n_exp0 + n_exp1 = n_exp) across 2x MTT S80
    // with 100% EXACT 50/50 compute balance (Top-4 on GPU0 + Top-4 on GPU1, globally normalized, zero duplicate!).
    if (gm::tp2_enabled_by_env() && !e->split_ && e->device_ == 0 && (n_exp % 2 == 0) &&
        gm::tp2_init_runtime()) {
        size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
        cudaSetDevice(0);
        const bool ok0 = (cudaMemGetInfo(&free0, &tot0) == cudaSuccess);
        cudaSetDevice(1);
        const bool ok1 = (cudaMemGetInfo(&free1, &tot1) == cudaSuccess);
        cudaSetDevice(0);
        // GPU0 hosts all-40-layer KV(4096) + prompt scratch (~3.5 GiB) + multiple whole-pass MUSA Graphs
        // (~250 MiB each in MUSA 4.3) + B2_1280 -> keep 6.6 GiB headroom on GPU0; GPU1 holds the larger
        // expert partition with >= 1.4 GiB headroom for Shadow MUSA Graphs (still exact Top-4+4 50/50 compute!).
        const size_t min_margin0 = size_t(6600) << 20;
        const size_t min_margin1 = size_t(1400) << 20;
        const size_t per_exp_all_layers = size_t(moe_layers) * u4_slot_bytes;
        const int max_e0 = (ok0 && free0 > min_margin0 + own_scratch_bytes + 256u)
            ? int((free0 - min_margin0 - own_scratch_bytes - 256u) / per_exp_all_layers)
            : 0;
        const int max_e1 = (ok1 && free1 > min_margin1 + 256u)
            ? int((free1 - min_margin1 - 256u) / per_exp_all_layers)
            : 0;
        // Maximize GPU0 share up to n_exp/2 (rounded down to multiple of 4) while GPU1 holds the remainder.
        int n_exp0 = std::min(n_exp / 2, (max_e0 / 4) * 4);
        if (const char* ov = std::getenv("HERD_MUSA_TP2_NEXP0"); ov && std::atoi(ov) >= 16) {
            n_exp0 = std::min(n_exp - 16, std::atoi(ov));
        }
        const int n_exp1 = n_exp - n_exp0;
        if (ok0 && ok1 && n_exp0 >= 16 && n_exp1 >= 16 && n_exp1 <= max_e1) {
            const size_t total0 = size_t(moe_layers) * size_t(n_exp0) * u4_slot_bytes;
            const size_t total1 = size_t(moe_layers) * size_t(n_exp1) * u4_slot_bytes;
            uint8_t* peer_exp = nullptr;
            if (gm::tp2_alloc_peer_experts(
                    e, e->n_layer_, n_exp, n_exp0, n_exp1, n_embd, n_ff,
                    0, gate_bytes, gate_bytes + up_bytes,
                    gm::imma_u4_scales_off(n_embd, n_ff), gm::imma_u4_wsums_off(n_embd, n_ff),
                    gm::imma_u4_scales_off(n_ff, n_embd), gm::imma_u4_wsums_off(n_ff, n_embd),
                    u4_slot_bytes, layer_mask, total1, &peer_exp)) {
                e->reserve_mib_ = 6600;
                e->exp_ = static_cast<uint8_t*>(e->dmalloc(total0 + own_scratch_bytes + 256u, "the TP2 expert cache"));
                if (cudaMemset(e->exp_, 0, total0 + own_scratch_bytes + 256u) != cudaSuccess) {
                    throw std::runtime_error("musa_fill_expert_cache(tp2): cudaMemset failed");
                }
                if (need_own_scratch) {
                    gm::imma_register_decode_scratch(e, e->exp_ + total0, own_scratch_bytes);
                }
                e->exp_at_ = 0;
                e->cached_ = 0;
                e->slot_max_ = u4_slot_bytes;
                e->n_trade_ = 1;

                const unsigned hw_threads = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
                constexpr int kBatch = 32;
                std::vector<uint8_t> host_batch(size_t(kBatch) * u4_slot_bytes);
                std::vector<void*> h_slots0(size_t(e->n_layer_) * size_t(n_exp0), nullptr);
                std::vector<void*> h_slots1(size_t(e->n_layer_) * size_t(n_exp1), nullptr);
                size_t peer_at = 0;
                const size_t max_mat_floats = size_t(n_embd) * size_t(n_ff);

                auto dequant_mat = [](uint32_t tp, const uint8_t* src, size_t row_bytes, float* dst, int ni, int no) {
                    for (int r = 0; r < no; ++r) {
                        const uint8_t* rs = src + size_t(r) * row_bytes;
                        float* rd = dst + size_t(r) * size_t(ni);
                        if (tp == ggml_f32) {
                            std::memcpy(rd, rs, size_t(ni) * sizeof(float));
                        } else if (tp == ggml_bf16) {
                            const auto* h = reinterpret_cast<const uint16_t*>(rs);
                            for (int j = 0; j < ni; ++j) {
                                uint32_t bits = uint32_t(h[j]) << 16;
                                float v = 0.0f;
                                std::memcpy(&v, &bits, sizeof(float));
                                rd[j] = v;
                            }
                        } else if (!strata::quant::dequant_row(static_cast<strata::quant::Type>(tp), rs, rd, ni)) {
                            std::memset(rd, 0, size_t(ni) * sizeof(float));
                        }
                    }
                };

                auto pack_and_copy_range = [&](Layer& L, int il, int global_start, int count_total,
                                               int target_dev, uint8_t* dev_base, size_t& dev_at,
                                               std::vector<void*>& slot_table, int local_stride) {
                    const size_t g_row_b = L.gu_bytes / size_t(n_ff);
                    const size_t u_row_b = L.u_bytes / size_t(n_ff);
                    const size_t d_row_b = L.d_bytes / size_t(n_embd);
                    for (int off = 0; off < count_total; off += kBatch) {
                        const int cnt = std::min(kBatch, count_total - off);
                        const unsigned n_thr = std::min(hw_threads, unsigned(cnt));
                        auto worker = [&](unsigned tid) {
                            std::vector<float> tmp(max_mat_floats);
                            for (int j = int(tid); j < cnt; j += int(n_thr)) {
                                const size_t ei = size_t(global_start + off + j);
                                uint8_t* dst = host_batch.data() + size_t(j) * u4_slot_bytes;
                                dequant_mat(L.gu_type, L.exp_gate + ei * L.gu_stride, g_row_b, tmp.data(), n_embd, n_ff);
                                gm::imma_pack_u4_rows(tmp.data(), dst, n_embd, n_ff, 0, n_ff);
                                dequant_mat(L.u_type, L.exp_up + ei * L.u_stride, u_row_b, tmp.data(), n_embd, n_ff);
                                gm::imma_pack_u4_rows(tmp.data(), dst + gate_bytes, n_embd, n_ff, 0, n_ff);
                                dequant_mat(L.d_type, L.exp_down + ei * L.d_bytes, d_row_b, tmp.data(), n_ff, n_embd);
                                gm::imma_pack_u4_rows(tmp.data(), dst + gate_bytes + up_bytes, n_ff, n_embd, 0, n_embd);
                            }
                        };
                        if (n_thr <= 1) {
                            worker(0);
                        } else {
                            std::vector<std::thread> pool;
                            pool.reserve(n_thr);
                            for (unsigned ti = 0; ti < n_thr; ++ti) pool.emplace_back(worker, ti);
                            for (auto& th : pool) th.join();
                        }

                        const size_t copy_bytes = size_t(cnt) * u4_slot_bytes;
                        uint8_t* dev_dst = dev_base + dev_at;
                        cudaSetDevice(target_dev);
                        if (const auto err = upload_pinned_h2d(dev_dst, host_batch.data(), copy_bytes);
                            err != cudaSuccess) {
                            cudaSetDevice(0);
                            throw std::runtime_error(std::string("tp2_fill_experts cudaMemcpy failed: ") +
                                                     cudaGetErrorString(err));
                        }
                        cudaSetDevice(0);
                        for (int j = 0; j < cnt; ++j) {
                            const int local_idx = off + j;
                            const int global_idx = global_start + local_idx;
                            uint8_t* p = dev_dst + size_t(j) * u4_slot_bytes;
                            slot_table[size_t(il) * size_t(local_stride) + size_t(local_idx)] = p;
                            L.slot[size_t(global_idx)] = p;
                            ++e->cached_;
                        }
                        dev_at += copy_bytes;
                    }
                };

                for (int il = 0; il < int(e->layers_.size()); ++il) {
                    Layer& L = e->layers_[size_t(il)];
                    if (!L.moe) continue;
                    L.slot_bytes = u4_slot_bytes;
                    L.trade = 0;
                    pack_and_copy_range(L, il, 0, n_exp0, 0, e->exp_, e->exp_at_, h_slots0, n_exp0);
                    pack_and_copy_range(L, il, n_exp0, n_exp1, 1, peer_exp, peer_at, h_slots1, n_exp1);
                    // Pre-mark resident EP=2 layer as on-card so the very first token records whole-pass MUSA Graph!
                    L.card = 1;
                }

                if (!gm::tp2_upload_slot_tables(e, h_slots0.data(), h_slots0.size(),
                                                h_slots1.data(), h_slots1.size())) {
                    throw std::runtime_error("musa_fill_expert_cache(tp2): tp2_upload_slot_tables failed");
                }
                e->full_bytes_ = total0;
                e->full_cached_ = e->cached_;
                e->freeze_experts_asked_ = true;
                e->freeze_experts_ = true;
                e->stage_trims_ = false;
                e->stage_wide_ = 0;
                e->stage_narrow_ = 0;
                e->stage_bytes_ = 0;

                std::fprintf(stderr,
                             "[herd-tp2-ep2] packed %d/%d ALL-U4 layers x (%d GPU0 + %d GPU1) experts "
                             "(Top-%d+%d exact 50/50 compute; %zu/%zu MiB exp_, zero duplicate; "
                             "GPU0 %zu MiB left, GPU1 %zu MiB left)\n",
                             moe_layers, moe_layers, n_exp0, n_exp1, e->n_used_ / 2, e->n_used_ / 2,
                             total0 >> 20, total1 >> 20,
                             (free0 > total0 ? (free0 - total0) : size_t(0)) >> 20,
                             (free1 > total1 ? (free1 - total1) : size_t(0)) >> 20);
                return;
            }
        } else {
            std::fprintf(stderr,
                         "[herd-tp2-ep2] VRAM check failed (free0=%zu MiB max_e0=%d, free1=%zu MiB max_e1=%d)\n",
                         free0 >> 20, max_e0, free1 >> 20, max_e1);
        }
    }

#endif

// === HERD_MUSA_SYM_EP2 / HERD_MUSA_TP2_DENSE (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:5269) ===
#if defined(__MUSA_BUILD__)
    if (e && rows >= 1 && rows <= 31 && e->all_cached() &&
        !e->bell_ && !e->card_far_ && !dump_blocks_imma(e) &&
        e->rl_ && e->xn_ && e->h_ && e->d_ && e->fo_) {
        int sym_owner = -1;
        if (const auto* syme = gm::sym_ep2_lookup(e, index, &sym_owner)) {
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            const int k_half = std::max(1, e->n_used_ / 2);
            if (ds && ds_bytes >= (size_t(1) << 20) && rows * k_half <= e->card_rows()) {
                constexpr size_t kHalf = size_t(512) << 10;
                uint8_t* x_sc = static_cast<uint8_t*>(ds);
                uint8_t* h_sc = x_sc + kHalf;
                if (gm::sym_ep2_moe_decode(*syme, sym_owner, index, e->rl_, e->xn_, e->h_, e->d_, e->fo_,
                                           x_sc, kHalf, h_sc, ds_bytes - kHalf,
                                           rows, e->n_used_, e->clamp_exp_[size_t(index)], e->st_)) {
                    g_moe_xn_cache.valid = false;
                    layer.card = 1;
                    e->moe_left_scale_ = nullptr;
                    e->moe_left_ = false;
                    return true;
                }
            }
        }
        if (const auto* tp2e = gm::tp2_lookup_experts(e, index)) {
            size_t ds_bytes = 0;
            void* ds = gm::imma_lookup_decode_scratch(e, &ds_bytes);
            const int k_half = std::max(1, e->n_used_ / 2);
            if (ds && ds_bytes >= (size_t(1) << 20) && rows * k_half <= e->card_rows()) {
                constexpr size_t kHalf = size_t(512) << 10;
                uint8_t* x_sc = static_cast<uint8_t*>(ds);
                uint8_t* h_sc = x_sc + kHalf;
                if (gm::tp2_moe_decode_balanced(*tp2e, index, e->rl_, e->xn_, e->h_, e->d_, e->fo_,
                                                x_sc, kHalf, h_sc, ds_bytes - kHalf,
                                                rows, e->n_used_, e->clamp_exp_[size_t(index)], e->st_)) {
                    g_moe_xn_cache.valid = false;
                    layer.card = 1;
                    e->moe_left_scale_ = nullptr;
                    e->moe_left_ = false;
                    return true;
                }
            }
        }
    }
#endif

// === HERD_MUSA_DFLASH2_DIR (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:5418) ===
                const bool has_df2_tap =
                    (q4_dc && q4_dc->df2_ && !q4_dc->rows_of_ && !q4_dc->in_step_ &&
                     index >= 0 && index < int(q4_dc->df2_tap_slot_.size()) &&
                     q4_dc->df2_tap_slot_[size_t(index)] >= 0) ||
                    (q4_dc && !q4_dc->df2_ && !q4_dc->rows_of_ && !q4_dc->in_step_ &&
                     musa_df2_g0_is_tap_layer(e, index));

// === HERD_MUSA_TP2_DENSE / HERD_MUSA_SYM_EP2 (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:5966) ===
#if defined(__MUSA_BUILD__)
                !gm::tp2_is_ready() && !gm::sym_ep2_is_ready() &&
#endif

// === HERD_MUSA_TP2_DENSE / HERD_MUSA_SYM_EP2 (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:6128) ===
#if defined(__MUSA_BUILD__)
    // Under Wave E TP=2/EP=2 or Wave E-Sym EP=2, expert sums are accumulated directly
    // into e->fo_ (after moe_shared finishes mul_sigmoid), so never defer expert sum.
    if (gm::tp2_is_ready() || gm::sym_ep2_is_ready()) return false;
#endif

// === HERD_MUSA_DFLASH2_DIR (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:7059) ===
#if defined(__MUSA_BUILD__)
    struct Df2AttnTapGuard {
        Qwen4* e;
        const Qwen4::GrWeights* w;
        const float* out_mixed;
        int n;
        int uncaught0;
        ~Df2AttnTapGuard() {
            if (g_df2_attn_tap_count.load(std::memory_order_relaxed) != 0 &&
                std::uncaught_exceptions() == uncaught0) {
                musa_df2_maybe_capture_attn_tap(e, *w, out_mixed, n);
            }
        }
    } df2_attn_tap_guard{e, &w, out_mixed, n, std::uncaught_exceptions()};
#endif
// (2 identical copies: q4_gr_read_musa & q4_gr_read_after_write_musa)

// === HERD_MUSA_TP2_DENSE (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:7707) ===
#if defined(__MUSA_BUILD__)
        for (int i = 0; i < count; ++i) {
            if (ws[i] && ws[i]->p && gm::tp2_lookup_dense(ws[i]->p)) {
                return false;
            }
        }
#endif

// === HERD_MUSA_TP2_DENSE (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:7987) ===
#if defined(__MUSA_BUILD__)
    if (const auto* tp2w = gm::tp2_lookup_dense(w.p)) {
        if (rows_per_x == 0 || rows_per_x == w.n_out) {
            void* sc = nullptr;
            size_t sc_bytes = 0;
            if (rows >= 32 && e->mqx_ && !e->prompt_lent_ && !e->work_lent_ && e->mqx_bytes_ > 0) {
                sc = e->mqx_;
                sc_bytes = e->mqx_bytes_;
            } else {
                sc = gm::imma_lookup_decode_scratch(e, &sc_bytes);
            }
            if (sc && gm::tp2_dense_forward(*tp2w, x, y, rows, w.scale, sc, sc_bytes, e->st_)) {
                return;
            }
        }
    }
#endif

// === HERD_MUSA_TP2_DENSE / HERD_MUSA_SYM_EP2 (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:8159) ===
                                        q4->all_cached() && !q4->bell_ && !q4->card_far_ && !q4->opt_.dump &&
                                        !gm::tp2_is_ready() && !gm::sym_ep2_is_ready()) {

// === HERD_MUSA_TP2_DENSE (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:8326) ===
#if defined(__MUSA_BUILD__)
    if (gm::tp2_lookup_dense(a.p) || gm::tp2_lookup_dense(b.p)) {
        e->lin(a, x, ya, rows, xq);
        e->lin(b, x, yb, rows, xq);
        return;
    }
#endif

// === HERD_MUSA_SYM_EP2 (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:9351) ===
    if (gm::sym_ep2_is_ready()) gm::sym_ep2_sync_peer(1 - dev);

// === HERD_MUSA_DFLASH2_DIR (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:9596) ===
    MusaDf2G0TapDesc g0_tap{};
    const bool g0_has_df2_tap = musa_df2_g0_tap_desc(e0, g0_tap) && n <= DFlash2Drafter::kMaxRows;

// === HERD_MUSA_DFLASH2_DIR (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:9607) ===
        wkey.push_back(0x53594D00 | (g0_has_df2_tap ? 16 : 0)); // 'SYM\0' namespace avoids colliding with upstream step_passes_ keys

// === HERD_MUSA_DFLASH2_DIR (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:9699) ===
            const bool is_g0_tap = g0_has_df2_tap && musa_df2_g0_is_tap_layer(e0, il);
            g_allow_defer_moe_combine =
                (q4_0 != nullptr && nxt < e0->hi_ && nxt < int(q4_0->blocks_.size()) &&
                 !q4_0->blocks_[size_t(nxt)].has_ple && !q4_0->df2_ && !is_g0_tap && !q4_0->opt_.dump);

// === HERD_MUSA_DFLASH2_DIR (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:9713) ===
    // Tell-Not-Ask 2-Engine Direct DMA D2D: GPU0 dma_st[0] pushes e0->r_ (+ optional GPU0 DF2 tap) + 4B flag to GPU1!
    const float* g0_tap_src = g0_has_df2_tap ? g0_tap.d_cur : nullptr;
    const size_t g0_tap_bytes = g0_has_df2_tap
        ? size_t(n) * size_t(g0_tap.g0_n_taps) * size_t(e0->n_embd_) * sizeof(float)
        : 0u;
    if (!gm::sym_pp_send_r_async(slot, e0->r_, r_bytes, e0->st_, nullptr, g0_tap_src, g0_tap_bytes)) return false;

// === HERD_MUSA_DFLASH2_DIR (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:9936) ===
    if (auto* q4_1_tap = dynamic_cast<Qwen4*>(e1); q4_1_tap && q4_1_tap->df2_ && n <= DFlash2Drafter::kMaxRows) {
        MusaDf2G0TapDesc g0_tap{};
        if (musa_df2_g1_tap_desc(e1, g0_tap)) {
            if (!gm::sym_pp_scatter_g0_taps_async(slot, q4_1_tap->df2_->landing(), /*out_row_off=*/0, n,
                                                  q4_1_tap->df2_->n_taps(), g0_tap.g0_n_taps,
                                                  g0_tap.g0_slot_ids, e1->n_embd_, e1->st_)) {
                return false;
            }
            musa_df2_note_g1_scattered(e1);
        }
    }

// === HERD_MUSA_SYM_EP2 (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:12370) ===
    // For n == 1 or under symmetric EP=2 (where both GPUs cooperate inside every layer), run single beat.
    if (n == 1 || gm::sym_ep2_is_ready()) {
        prepare_group(seqs, n);
        if (!sym_pp_launch_stage0(e0, seqs, tokens, n, /*slot=*/0, /*prev_slot=*/-1, /*allow_graph=*/true)) {
            cudaSetDevice(prev_dev);
            fallback_step3();
            return;
        }
        if (gm::sym_ep2_is_ready()) {
            // MTT S80 same-card dual-compute-stream serialization invariant:
            // drain GPU0 stage0 + GPU1 ep_peer_st[1] before launching GPU1 e1->st_ wait_flag!
            cudaSetDevice(0);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
            gm::sym_ep2_sync_peer(1);
        }
        if (!sym_pp_launch_stage1(e1, seqs, tokens, n, /*slot=*/0, picks, /*eval_dst=*/false, /*allow_graph=*/true)) {
            cudaSetDevice(prev_dev);
            fallback_step3();
            return;
        }
        cudaSetDevice(1);
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
        if (gm::sym_ep2_is_ready()) gm::sym_ep2_sync_peer(0);

// === HERD_MUSA_SYM_EP2 (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:12513) ===
    const bool ep2_on = gm::sym_ep2_is_ready();
#if defined(__MUSA_BUILD__)
    const bool use_split_lmhead = !ep2_on && eff_picks && gm::sym_split_lmhead_enabled_by_env() &&

// === HERD_MUSA_SYM_EP2 (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:12539) ===
    if (ep2_on) {
        // MTT S80 hardware invariant: drain GPU1 ep_peer_st[1] before starting GPU1 e1->st_ wait_flag!
        cudaSetDevice(0);
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
        gm::sym_ep2_sync_peer(1);
    }

// === HERD_MUSA_SYM_EP2 (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:12566) ===
    if (ep2_on) gm::sym_ep2_sync_peer(0);
    if (want_fast_picks) {
        g_fast_picks.base_ptr = e1->h_logits_;

// === HERD_MUSA_DFLASH2_DIR (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:12783) ===
    MusaDf2G0TapDesc g0_tap{};
    const bool g0_has_df2_tap = musa_df2_g0_tap_desc(e0, g0_tap) && t <= DFlash2Drafter::kMaxRows;

// === HERD_MUSA_DFLASH2_DIR (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:12789) ===
        wkey.push_back((sibling_tree ? 0x53595420 : 0x53594D20) | (g0_has_df2_tap ? 16 : 0)); // 'SYM '/'SYT ' window GPU0 namespace

// === HERD_MUSA_DFLASH2_DIR (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:12897) ===
            const int nxt = e0->next_layer(il);
            const bool is_g0_tap = g0_has_df2_tap && musa_df2_g0_is_tap_layer(e0, il);
            const bool allow_defer =
                (q4_0 != nullptr && nxt < e0->hi_ && nxt < int(q4_0->blocks_.size()) &&
                 !q4_0->blocks_[size_t(nxt)].has_ple && !q4_0->df2_ && !is_g0_tap && !q4_0->opt_.dump);
            if (t * e0->n_used_ <= e0->card_rows()) {

// === HERD_MUSA_DFLASH2_DIR (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:12983) ===
                const int nxt = e0->next_layer(il);
                const bool is_g0_tap = g0_has_df2_tap && musa_df2_g0_is_tap_layer(e0, il);
                const bool allow_defer =
                    (q4_0 != nullptr && nxt < e0->hi_ && nxt < int(q4_0->blocks_.size()) &&
                     !q4_0->blocks_[size_t(nxt)].has_ple && !q4_0->df2_ && !is_g0_tap && !q4_0->opt_.dump);

// === HERD_MUSA_DFLASH2_DIR (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:13038) ===
            const int nxt = e0->next_layer(il);
            const bool is_g0_tap = g0_has_df2_tap && musa_df2_g0_is_tap_layer(e0, il);
            const bool allow_defer =
                (q4_0 != nullptr && nxt < e0->hi_ && nxt < int(q4_0->blocks_.size()) &&
                 !q4_0->blocks_[size_t(nxt)].has_ple && !q4_0->df2_ && !is_g0_tap && !q4_0->opt_.dump);
            sym_pp_window_moe_layer(e0, L, il, t, allow_defer);

// === HERD_MUSA_DFLASH2_DIR (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:13051) ===
    const float* g0_tap_src = g0_has_df2_tap ? g0_tap.d_cur : nullptr;
    const size_t g0_tap_bytes = g0_has_df2_tap
        ? size_t(t) * size_t(g0_tap.g0_n_taps) * size_t(e0->n_embd_) * sizeof(float)
        : 0u;
    if (!gm::sym_pp_send_r_async(slot, e0->r_, r_bytes, e0->st_, host_pass_dst, g0_tap_src, g0_tap_bytes)) {

// === HERD_MUSA_DFLASH2_DIR (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:13462) ===
    if (auto* q4_1_tap = dynamic_cast<Qwen4*>(e1); q4_1_tap && q4_1_tap->df2_ && t <= DFlash2Drafter::kMaxRows) {
        MusaDf2G0TapDesc g0_tap{};
        if (musa_df2_g1_tap_desc(e1, g0_tap)) {
            if (!gm::sym_pp_scatter_g0_taps_async(slot, q4_1_tap->df2_->landing(), out_row_off, t,
                                                  q4_1_tap->df2_->n_taps(), g0_tap.g0_n_taps,
                                                  g0_tap.g0_slot_ids, e1->n_embd_, e1->st_)) {
                return false;
            }
        }
    }

// === HERD_MUSA_SYM_EP2 (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:17169) ===
            gm::sym_split_lmhead_enabled_by_env() && gm::sym_pp_is_ready() && !gm::sym_ep2_is_ready() &&

// === HERD_MUSA_DFLASH2_DEBUG (CASCADE_STRIP_OFF, features/grouped-moe/src/seams.cpp:17210) ===
        if (e1 && e1->block_guess_) {
            const bool dbg_df2 = (i == 0 && std::getenv("HERD_MUSA_DFLASH2_DEBUG") != nullptr);
            const auto t_dr0 = dbg_df2 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const int32_t tok0 = e1->draft(token, i, prob);
            e->block_n_ = e1->block_n_;
            if (e->h_block_ && e1->h_block_ && e->h_block_ != e1->h_block_) {
                for (int k = 0; k < e1->block_n_; ++k) e->h_block_[k] = e1->h_block_[k];
            }
            if (dbg_df2) {
                const double dr_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dr0).count();
                std::fprintf(stderr, "[herd-df2] pos=%lld tok=%d dr_ms=%.2f n=%d d0=%d(%.2f)\n",
                             (long long)e1->pos_, token, dr_ms, e1->block_n_,
                             e1->block_n_ > 0 ? e1->h_block_[0].token : -1,
                             e1->block_n_ > 0 ? e1->h_block_[0].prob : -1.f);
            }
            return tok0;
        }

// === HERD_MUSA_SYM_EP2 / HERD_MUSA_BATCH_MTP (STRIP_LOSER_OFF / MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:17363) ===
    if (!musa_batch_mtp_enabled() || !e0 || !seqs || !tokens || n < 1 || !sym_pp_can_take_pair(e0, 2) ||
        gm::sym_ep2_is_ready()) {

// === HERD_MUSA_SYM_EP2 (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:17892) ===
    const bool ep2_on = gm::sym_ep2_is_ready();
#if defined(__MUSA_BUILD__)
    const bool use_split_lmhead = !ep2_on && eff_picks && t >= 1 && t <= 4 &&

// === HERD_MUSA_SYM_EP2 (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:17927) ===
    if (ep2_on) {
        cudaSetDevice(0);
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
        gm::sym_ep2_sync_peer(1);
    }

// === HERD_MUSA_SYM_EP2 (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:17951) ===
    if (ep2_on) gm::sym_ep2_sync_peer(0);
    if (pass_dst) gm::sym_pp_wait_dma_done(0);

// === HERD_MUSA_SYM_EP2 (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:12585) ===
    if (ep2_on) {
        cudaSetDevice(0);
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0->st_));
    }
// (2 identical copies: eval & window)

// === HERD_MUSA_DFLASH2_DIR / HERD_MUSA_DF2_* / STRATA_POLY_DF2_* (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:17986) ===
#if defined(__MUSA_BUILD__)
// Wave X14-B: Dual-card L2 DFlash-2 8-row block-diffusion drafter bridge (0 upstream edits).
// Activated strictly opt-in via HERD_MUSA_DFLASH2_DIR=<dir> or --dflash2 <dir> with --layer-split <= 20
// (so all 5 tap_layers [20,24,28,32,36] reside locally on GPU1 e1 with 0 cross-card tap copies).
struct MusaDflash2SplitState {
    const Engine* owner = nullptr;
    Qwen4* e0 = nullptr;
    Qwen4* e1 = nullptr;
    void* df2_head_dev = nullptr;
    size_t df2_head_bytes = 0;
    std::unique_ptr<DFlash2Drafter> slots[2];
    std::unique_ptr<gm::MusaFastDflash2> fast_df2;
    // DF2-DUAL C3: per-slot second FastDF2 instance (shares weights with fast_df2
    // via clone_shared_weights_from, independent tap/KV state). Released before
    // the master in musa_dflash2_split_destroy.
    std::unique_ptr<gm::MusaFastDflash2> fast_df2_1;
    // Wave DF2-DUAL: bound_ seq id first routed to slot 0 during prompt reads
    // (-1 = none seen since reset); later distinct seqs route to slot 1.
    int prompt_seq0 = -1;
    // Persistent seq -> FastDF2 instance binding shared by prompt ingestion
    // and the dual-slot beat loop. Each bound seq owns one landing backup.
    int df2_seq_owner[2] = {-1, -1};
    float* df2_backup_slots[2] = {nullptr, nullptr};
    // DF2-DUAL S1: prompt reads on seq0 stage taps in h_df2_ring_ until
    // copy_seq(0, slot) replays them into the destination FastDF2 slot.
    int64_t df2_stage_lo = -1;
    int64_t df2_stage_hi = -1;
    int df2_stage_from = -1;
    int64_t df2_ring_seq0_valid_hi = 0;
    bool seq0_solo_active = false;
    int64_t seq0_last_pos = -1;
    bool df2_owner_poison[2] = {false, false};
    bool df2_stage_error = false;
    // Wave X17-A: Cross-card GPU0 tap capture state (unlocks --layer-split 22 with taps [19,23,27,31,35]).
    std::vector<int> g0_tap_slot;   // [n_layer]: global tap slot [0..n_taps) or -1
    std::vector<int> g0_tap_local;  // [n_layer]: GPU0 local tap index [0..g0_n_taps) or -1
    std::vector<int> g0_slot_ids;   // [g0_n_taps]: global tap slot for each GPU0 local tap
    float* d_g0_tap_cur = nullptr;  // GPU0 staging buffer [kMaxRows, g0_n_taps, n_embd]
    bool g0_ring_dirty = false;
    bool g0_eval_scattered = false;
    int g0_n_taps = 0;
    bool tap_attn_mix = false;
    bool active = false;
    ~MusaDflash2SplitState() = default;
};

struct MusaDf2AttnTapEntry {
    const Qwen4::GrWeights* hc_attn = nullptr;
    int global_slot = -1;
    int local_k = -1;
};

struct MusaDf2AttnTapTable {
    Qwen4* owner_e1 = nullptr;
    MusaDflash2SplitState* split_st = nullptr;
    bool is_gpu0 = false;
    int n_taps = 0;
    int g0_n_taps = 0;
    int count = 0;
    MusaDf2AttnTapEntry entries[8]{};
};

bool musa_df2_tap_attn_mix_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_DF2_TAP_MODE");
    if (!v || v[0] == '\0') return true;
    if (std::strcmp(v, "attn_mix") == 0 || (v[0] == '1' && v[1] == '\0')) return true;
    if (std::strcmp(v, "hc_mean") == 0 || (v[0] == '0' && v[1] == '\0')) return false;
    std::fprintf(stderr,
                 "[herd-df2] FATAL: unknown HERD_MUSA_DF2_TAP_MODE='%s' (expected attn_mix|hc_mean|1|0)\n",
                 v);
    std::abort();
}

int musa_df2_slot_for_seq(MusaDflash2SplitState* st, int seq, bool allocate) noexcept {
    if (!st || seq < 0) return -1;
    for (int slot = 0; slot < 2; ++slot) {
        if (st->df2_seq_owner[slot] == seq) return slot;
    }
    if (!allocate) return -1;
    for (int slot = 0; slot < 2; ++slot) {
        if (st->df2_seq_owner[slot] < 0) {
            st->df2_seq_owner[slot] = seq;
            if (slot == 0) st->prompt_seq0 = seq;
            return slot;
        }
    }
    return -1;
}

static bool musa_df2_dual_env_on() noexcept {
    const char* v = std::getenv("HERD_MUSA_DF2_DUAL");
    return v && v[0] == '1' && v[1] == '\0';
}

static bool musa_df2_dual_stage_active(const Qwen4* self, const MusaDflash2SplitState* st) noexcept {
    return self && st && st->fast_df2 && st->fast_df2_1 && musa_df2_dual_env_on() && self->bound_ == 0;
}

static void musa_df2_record_stage_range(MusaDflash2SplitState* st, int64_t pos0, int64_t n) noexcept {
    if (!st || n <= 0) return;
    const int64_t end = pos0 + n;
    if (st->df2_stage_lo < 0 || pos0 < st->df2_stage_lo) st->df2_stage_lo = pos0;
    if (end > st->df2_stage_hi) st->df2_stage_hi = end;
    if (pos0 == 0) {
        st->df2_ring_seq0_valid_hi = end;
    } else if (pos0 <= st->df2_ring_seq0_valid_hi && end > st->df2_ring_seq0_valid_hi) {
        st->df2_ring_seq0_valid_hi = end;
    }
}

// Copy the rows of `landing` into the host ring. When `skip_g0` is non-null, its
// g0_slot_ids columns (GPU0 taps already D2H'd into h_df2_ring_ by the read-path
// layer_tail) are left untouched so stale GPU0 columns in landing cannot overwrite
// the correct ring rows.
static bool musa_df2_stage_landing_to_ring(Qwen4* self, int64_t pos0, int n,
                                           const MusaDflash2SplitState* skip_g0 = nullptr) noexcept {
    if (!self || !self->df2_ || !self->h_df2_ring_ || n <= 0) return false;
    const int nt = self->df2_->n_taps();
    if (nt <= 0) return false;
    const size_t n_embd = size_t(self->n_embd_);
    const size_t tap_floats = size_t(nt) * n_embd;
    const float* landing = self->df2_->landing();
    if (!landing) return false;
    const bool has_g0 = (skip_g0 != nullptr && !skip_g0->g0_slot_ids.empty());
    cudaStream_t st = static_cast<cudaStream_t>(self->st_);
    for (int r = 0; r < n; ++r) {
        const int64_t p = pos0 + int64_t(r);
        const int rslot = int(int(p % Qwen4::kDf2Ring));
        const float* src = landing + size_t(r) * tap_floats;
        float* dst = self->h_df2_ring_ + size_t(rslot) * tap_floats;
        if (!has_g0) {
            if (cudaMemcpyAsync(dst, src, tap_floats * sizeof(float),
                                cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            continue;
        }
        for (int slot = 0; slot < nt; ++slot) {
            bool skip = false;
            for (const int gs : skip_g0->g0_slot_ids) {
                if (gs == slot) {
                    skip = true;
                    break;
                }
            }
            if (skip) continue;
            const size_t off = size_t(slot) * n_embd;
            if (cudaMemcpyAsync(dst + off, src + off, n_embd * sizeof(float),
                                cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
        }
    }
    if (st && cudaStreamSynchronize(st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

static bool musa_df2_stage_gpu0_eval_taps(MusaDflash2SplitState* st, int64_t pos0, int n) noexcept {
    if (!st || !st->fast_df2 || n <= 0) return true;
    if (st->g0_n_taps <= 0 || !st->d_g0_tap_cur) return true;
    Qwen4* e0 = st->e0;
    Qwen4* e1 = st->e1;
    if (!e0 || !e1 || !e1->df2_ || !e1->h_df2_ring_) return false;
    const int nt = e1->df2_->n_taps();
    const int g0 = st->g0_n_taps;
    if (nt <= 0 || g0 <= 0 || g0 > int(st->g0_slot_ids.size())) return false;
    const int row_base = e0->df2_row_off_;
    if (row_base < 0 || row_base + n > DFlash2Drafter::kMaxRows) return false;
    const size_t n_embd = size_t(e1->n_embd_);
    int prev_dev = 0;
    if (cudaGetDevice(&prev_dev) != cudaSuccess) return false;
    if (cudaSetDevice(0) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    cudaStream_t est = static_cast<cudaStream_t>(e0->st_);
    bool ok = true;
    if (e0->st_ && cudaStreamSynchronize(est) != cudaSuccess) {
        (void)cudaGetLastError();
        ok = false;
    }
    for (int r = 0; ok && r < n; ++r) {
        const int src_row = row_base + r;
        const int64_t p = pos0 + int64_t(r);
        const int rslot = int(int(p % Qwen4::kDf2Ring));
        for (int lk = 0; lk < g0; ++lk) {
            const int gslot = st->g0_slot_ids[size_t(lk)];
            if (gslot < 0 || gslot >= nt) { ok = false; break; }
            const float* src = st->d_g0_tap_cur +
                               (size_t(src_row) * size_t(g0) + size_t(lk)) * n_embd;
            float* dst = e1->h_df2_ring_ +
                         (size_t(rslot) * size_t(nt) + size_t(gslot)) * n_embd;
            if (cudaMemcpyAsync(dst, src, n_embd * sizeof(float),
                                cudaMemcpyDeviceToHost, est) != cudaSuccess) {
                (void)cudaGetLastError();
                ok = false;
                break;
            }
        }
    }
    if (ok && e0->st_ && cudaStreamSynchronize(est) != cudaSuccess) {
        (void)cudaGetLastError();
        ok = false;
    }
    if (cudaSetDevice(prev_dev) != cudaSuccess) (void)cudaGetLastError();
    return ok;
}

static bool musa_df2_replay_ring_range(Qwen4* self, gm::MusaFastDflash2* route,
                                       int64_t start, int64_t end) noexcept {
    if (!self || !route || !self->df2_ || !self->h_df2_ring_ || end <= start) return true;
    const size_t tap_floats = size_t(self->df2_->n_taps()) * size_t(self->n_embd_);
    const auto& cfg = route->config();
    const int64_t keep = cfg.use_sliding_window ? int64_t(cfg.sliding_window) : int64_t(Qwen4::kDf2Ring);
    if (keep > 0 && end - start > keep) start = end - keep;
    int64_t cur = start;
    while (cur < end) {
        const int rslot = int(cur % Qwen4::kDf2Ring);
        const int m = int(std::min<int64_t>({int64_t(Qwen4::kDf2StageRows), end - cur,
                                             int64_t(Qwen4::kDf2Ring - rslot)}));
        if (upload_pinned_h2d(self->d_df2_stage_, self->h_df2_ring_ + size_t(rslot) * tap_floats,
                              size_t(m) * tap_floats * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        std::string err;
        if (!route->context(self->d_df2_stage_, m, cur, route->stream(), err)) return false;
        cur += m;
    }
    return true;
}

std::atomic<int> g_df2_crosstap_count{0};
std::atomic<int> g_df2_attn_tap_count{0};

std::mutex& musa_dflash2_split_mu() {
    static std::mutex mu;
    return mu;
}

std::unordered_map<const Engine*, std::unique_ptr<MusaDflash2SplitState>>& musa_dflash2_split_map() {
    static std::unordered_map<const Engine*, std::unique_ptr<MusaDflash2SplitState>> m;
    return m;
}

std::unordered_map<const Engine*, MusaDf2AttnTapTable>& musa_df2_attn_tap_map() {
    static std::unordered_map<const Engine*, MusaDf2AttnTapTable> m;
    return m;
}

void musa_df2_attn_tap_register(const Engine* key, const MusaDf2AttnTapTable& tab) noexcept {
    if (!key || tab.count <= 0) return;
    std::lock_guard<std::mutex> lk(musa_dflash2_split_mu());
    auto& m = musa_df2_attn_tap_map();
    const bool inserted = (m.find(key) == m.end());
    m[key] = tab;
    if (inserted) {
        g_df2_attn_tap_count.fetch_add(1, std::memory_order_release);
    }
}

void musa_df2_attn_tap_unregister(const Engine* key) noexcept {
    if (!key) return;
    std::lock_guard<std::mutex> lk(musa_dflash2_split_mu());
    auto& m = musa_df2_attn_tap_map();
    auto it = m.find(key);
    if (it != m.end()) {
        m.erase(it);
        g_df2_attn_tap_count.fetch_sub(1, std::memory_order_acq_rel);
    }
}

void musa_df2_maybe_capture_attn_tap(Qwen4* e, const Qwen4::GrWeights& w, const float* out_mixed, int n) noexcept {
    if (g_df2_attn_tap_count.load(std::memory_order_relaxed) == 0 || !e || !out_mixed || n <= 0) return;
    if (e->rows_of_ || e->in_step_ || out_mixed != e->xn_) return;
    MusaDf2AttnTapTable tab{};
    {
        std::lock_guard<std::mutex> lk(musa_dflash2_split_mu());
        auto& m = musa_df2_attn_tap_map();
        auto it = m.find(e);
        if (it == m.end()) return;
        tab = it->second;
    }
    int global_slot = -1;
    int local_k = -1;
    for (int i = 0; i < tab.count; ++i) {
        if (tab.entries[i].hc_attn == &w) {
            global_slot = tab.entries[i].global_slot;
            local_k = tab.entries[i].local_k;
            break;
        }
    }
    if (global_slot < 0) return;

    const int N = e->n_embd_;
    const int nt = tab.n_taps;
    if (!tab.is_gpu0) {
        if (!e->df2_) return;
        if (!e->in_read_ && e->df2_row_off_ + n <= DFlash2Drafter::kMaxRows) {
            float* dst = e->df2_->landing() +
                         (size_t(e->df2_row_off_) * size_t(nt) + size_t(global_slot)) * size_t(N);
            DFlash2Drafter::tap_copy_rows(out_mixed, int64_t(N), dst, int64_t(nt) * int64_t(N), N, n, e->st_);
        } else if (!e->recording_ && e->h_df2_ring_) {
            const size_t dpitch = size_t(nt) * size_t(N) * sizeof(float);
            const size_t spitch = size_t(N) * sizeof(float);
            const int64_t p0 = e->pos_;
            int off = 0;
            while (off < n) {
                const int rslot = int((p0 + off) % Qwen4::kDf2Ring);
                const int m = std::min(n - off, Qwen4::kDf2Ring - rslot);
                float* dst = e->h_df2_ring_ +
                             (size_t(rslot) * size_t(nt) + size_t(global_slot)) * size_t(N);
                const float* src = out_mixed + size_t(off) * size_t(N);
                if (cudaMemcpy2DAsync(dst, dpitch, src, spitch, spitch, size_t(m),
                                      cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e->st_)) != cudaSuccess) {
                    (void)cudaGetLastError();
                    std::fprintf(stderr, "[herd-df2] FATAL: MusaDflash2 GPU1 attn_mix tap d2h failed\n");
                    std::abort();
                }
                off += m;
            }
            e->df2_ring_dirty_ = true;
        }
    } else {
        MusaDflash2SplitState* st = tab.split_st;
        if (!st || !st->active || st->g0_n_taps <= 0 || !st->e1 || !st->e1->df2_ || local_k < 0) return;
        if (!e->in_read_ && e->df2_row_off_ + n <= DFlash2Drafter::kMaxRows) {
            if (!st->d_g0_tap_cur) return;
            float* dst = st->d_g0_tap_cur +
                         (size_t(e->df2_row_off_) * size_t(tab.g0_n_taps) + size_t(local_k)) * size_t(N);
            DFlash2Drafter::tap_copy_rows(out_mixed, int64_t(N), dst,
                                          int64_t(tab.g0_n_taps) * int64_t(N), N, n, e->st_);
        } else if (!e->recording_ && st->e1->h_df2_ring_) {
            const size_t dpitch = size_t(nt) * size_t(N) * sizeof(float);
            const size_t spitch = size_t(N) * sizeof(float);
            const int64_t p0 = e->pos_;
            int off = 0;
            while (off < n) {
                const int rslot = int((p0 + off) % Qwen4::kDf2Ring);
                const int m = std::min(n - off, Qwen4::kDf2Ring - rslot);
                float* dst = st->e1->h_df2_ring_ +
                             (size_t(rslot) * size_t(nt) + size_t(global_slot)) * size_t(N);
                const float* src = out_mixed + size_t(off) * size_t(N);
                if (cudaMemcpy2DAsync(dst, dpitch, src, spitch, spitch, size_t(m),
                                      cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(e->st_)) != cudaSuccess) {
                    (void)cudaGetLastError();
                    std::fprintf(stderr, "[herd-df2] FATAL: MusaDflash2 GPU0 attn_mix tap d2h failed\n");
                    std::abort();
                }
                off += m;
            }
            st->g0_ring_dirty = true;
        }
    }
}

MusaDflash2SplitState* musa_dflash2_split_lookup(const Engine* e0) noexcept {
    if (!e0) return nullptr;
    std::lock_guard<std::mutex> lk(musa_dflash2_split_mu());
    auto& m = musa_dflash2_split_map();
    auto it = m.find(e0);
    return (it != m.end() && it->second && it->second->active) ? it->second.get() : nullptr;
}

MusaDflash2SplitState* musa_dflash2_split_lookup_by_e1(const Qwen4* q1) noexcept {
    if (!q1) return nullptr;
    std::lock_guard<std::mutex> lk(musa_dflash2_split_mu());
    for (auto& kv : musa_dflash2_split_map()) {
        if (kv.second && kv.second->active && kv.second->e1 == q1) return kv.second.get();
    }
    return nullptr;
}

bool musa_df2_g0_is_tap_layer(const Engine* e0, int il) noexcept {
    if (g_df2_crosstap_count.load(std::memory_order_relaxed) == 0 || !e0 || il < 0) return false;
    const MusaDflash2SplitState* st = musa_dflash2_split_lookup(e0);
    return st != nullptr && st->g0_n_taps > 0 &&
           il < int(st->g0_tap_local.size()) && st->g0_tap_local[size_t(il)] >= 0;
}

bool musa_df2_g0_tap_desc(const Engine* e0, MusaDf2G0TapDesc& out) noexcept {
    if (g_df2_crosstap_count.load(std::memory_order_relaxed) == 0 || !e0) return false;
    const MusaDflash2SplitState* st = musa_dflash2_split_lookup(e0);
    if (!st || st->g0_n_taps <= 0 || !st->d_g0_tap_cur) return false;
    out.d_cur = st->d_g0_tap_cur;
    out.g0_slot_ids = st->g0_slot_ids.data();
    out.g0_n_taps = st->g0_n_taps;
    return true;
}

void musa_df2_note_g1_scattered(const Engine* e1) noexcept {
    if (g_df2_crosstap_count.load(std::memory_order_relaxed) == 0 || !e1) return;
    const auto* q1 = dynamic_cast<const Qwen4*>(e1);
    MusaDflash2SplitState* st = musa_dflash2_split_lookup_by_e1(q1);
    if (st && st->active) st->g0_eval_scattered = true;
}

static bool musa_df2_scatter_fallback_g0_eval_to_landing(Qwen4* self, MusaDflash2SplitState* st, int n) noexcept {
    if (!self || !self->df2_ || !st || !st->e0 || st->g0_n_taps <= 0 || !st->d_g0_tap_cur || n <= 0) return true;
    const int nt = self->df2_->n_taps();
    const int g0 = st->g0_n_taps;
    const int row_base = st->e0->df2_row_off_;
    if (nt <= 0 || g0 > int(st->g0_slot_ids.size()) || row_base < 0 || row_base + n > DFlash2Drafter::kMaxRows) {
        return false;
}
    float* landing = self->df2_->landing();
    if (!landing) return false;
    const size_t n_embd = size_t(self->n_embd_);
    std::vector<float> h_tmp(size_t(n) * size_t(g0) * n_embd);
    int prev_dev = 0;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (cudaSetDevice(0) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
}
    cudaStream_t st0 = static_cast<cudaStream_t>(st->e0->st_);
    bool ok = (cudaMemcpyAsync(h_tmp.data(),
                               st->d_g0_tap_cur + size_t(row_base) * size_t(g0) * n_embd,
                               h_tmp.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, st0) == cudaSuccess) &&
              (cudaStreamSynchronize(st0) == cudaSuccess);
    if (!ok) (void)cudaGetLastError();
    if (ok) {
        if (cudaSetDevice(1) != cudaSuccess) {
            (void)cudaGetLastError();
            ok = false;
        } else {
            cudaStream_t st1 = static_cast<cudaStream_t>(self->st_);
            for (int r = 0; ok && r < n; ++r) {
                for (int lk = 0; lk < g0; ++lk) {
                    const int gslot = st->g0_slot_ids[size_t(lk)];
                    if (gslot < 0 || gslot >= nt) { ok = false; break; }
                    const float* src = h_tmp.data() + (size_t(r) * size_t(g0) + size_t(lk)) * n_embd;
                    float* dst = landing + (size_t(r) * size_t(nt) + size_t(gslot)) * n_embd;
                    if (cudaMemcpyAsync(dst, src, n_embd * sizeof(float),
                                        cudaMemcpyHostToDevice, st1) != cudaSuccess) {
                        (void)cudaGetLastError();
                        ok = false;
                        break;
}
}
}
}
}
    if (have_prev) (void)cudaSetDevice(prev_dev);
    return ok;
}

bool musa_df2_g1_tap_desc(const Engine* e1, MusaDf2G0TapDesc& out) noexcept {
    if (g_df2_crosstap_count.load(std::memory_order_relaxed) == 0 || !e1) return false;
    const auto* q1 = dynamic_cast<const Qwen4*>(e1);
    const MusaDflash2SplitState* st = musa_dflash2_split_lookup_by_e1(q1);
    if (!st || st->g0_n_taps <= 0 || st->g0_slot_ids.empty()) return false;
    out.d_cur = st->d_g0_tap_cur;
    out.g0_slot_ids = st->g0_slot_ids.data();
    out.g0_n_taps = st->g0_n_taps;
    return true;
}

void musa_dflash2_split_destroy(const Engine* e0) noexcept {
    if (!e0) return;
    musa_df2_attn_tap_unregister(e0);
    std::unique_ptr<MusaDflash2SplitState> st;
    {
        std::lock_guard<std::mutex> lk(musa_dflash2_split_mu());
        auto& m = musa_dflash2_split_map();
        auto it = m.find(e0);
        if (it == m.end()) return;
        st = std::move(it->second);
        m.erase(it);
    }
    if (!st) return;
    if (st->e1) musa_df2_attn_tap_unregister(st->e1);
    if (st->e0) musa_df2_attn_tap_unregister(st->e0);
    if (st->g0_n_taps > 0) {
        g_df2_crosstap_count.fetch_sub(1, std::memory_order_acq_rel);
    }
    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    (void)cudaSetDevice(1);
    if (st->fast_df2_1) {
        st->fast_df2_1->release();
        st->fast_df2_1.reset();
    }
    if (st->fast_df2) {
        st->fast_df2->release();
        st->fast_df2.reset();
    }
    if (st->e1) {
        if (st->e1->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(st->e1->st_));
        if (st->e1->ev_df2_tap_) {
            (void)cudaEventDestroy((cudaEvent_t) st->e1->ev_df2_tap_);
            st->e1->ev_df2_tap_ = nullptr;
        }
        st->e1->df2_.reset();
        st->e1->block_guess_ = false;
        st->e1->draft_ = false;
        st->e1->h_df2_ring_ = nullptr;
        st->e1->d_df2_stage_ = nullptr;
        st->e1->d_df2_backup_ = nullptr;
        st->df2_backup_slots[0] = nullptr;
        st->df2_backup_slots[1] = nullptr;
    }
    if (st->e0) {
        st->e0->block_guess_ = false;
    }
    st->slots[0].reset();
    st->slots[1].reset();
    if (st->df2_head_dev) {
        (void)cudaFree(st->df2_head_dev);
        st->df2_head_dev = nullptr;
    }
    if (st->d_g0_tap_cur) {
        (void)cudaSetDevice(0);
        if (st->e0 && st->e0->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(st->e0->st_));
        (void)cudaFree(st->d_g0_tap_cur);
        st->d_g0_tap_cur = nullptr;
    }
    (void)cudaSetDevice(prev_dev);
}

bool musa_dflash2_split_init(Engine* eng, const Options& o) noexcept {
    if (!eng || !eng->next_ || gm::sym_tp2_enabled_by_env()) return false;
    const char* env_dir = std::getenv("HERD_MUSA_DFLASH2_DIR");
    std::string dir;
    if (env_dir && env_dir[0] != '\0') {
        if (std::strcmp(env_dir, "0") == 0 || std::strcmp(env_dir, "off") == 0) return false;
        dir = env_dir;
    } else if (!o.draft_model.empty()) {
        const std::string& dm = o.draft_model;
        const bool ends_gguf = dm.size() >= 5 && dm.compare(dm.size() - 5, 5, ".gguf") == 0;
        if (ends_gguf) return false;
        dir = dm;
    } else {
        return false;
    }
    auto* q4_0 = dynamic_cast<Qwen4*>(eng);
    auto* q4_1 = dynamic_cast<Qwen4*>(eng->next_.get());
    if (!q4_0 || !q4_1 || eng->device_ != 0 || q4_1->device_ != 1) return false;
    if (eng->opt_.window < 2 || eng->opt_.window > 8) {
        std::fprintf(stderr,
                     "[herd-df2] FATAL: DFlash-2 requires --window in [2..8], got %d (refusing to guess)\n",
                     eng->opt_.window);
        std::abort();
    }
    const auto* out_u4 = gm::imma_lookup_u4_dense(q4_1->output_.p);
    // Mirror Qwen4::load head_rows selection exactly: an env variable that is
    // present but invalid must not fall through to the draft-vocab branches.
    int64_t head_rows = q4_1->n_vocab_;
    if (const char* dv = std::getenv("STRATA_POLY_DF2_VOCAB"); dv && *dv) {
        const int v = std::atoi(dv);
        if (v > 0 && v < q4_1->n_vocab_) head_rows = v;
    } else if (q4_1->opt_.draft_vocab > 0 && q4_1->opt_.draft_vocab < q4_1->n_vocab_) {
        head_rows = q4_1->opt_.draft_vocab;
    } else if (q4_1->opt_.draft_vocab < 0) {
        head_rows = q4_1->draft_rows();
    }
    const int u3_full_rows = out_u4 ? out_u4->n_out : 0;
    const int u3_full_padded_rows = out_u4 && out_u4->n_out_padded > 0 ? out_u4->n_out_padded : u3_full_rows;
    // U3_g256 stores 64-row blocks in ascending row order and reads metadata
    // only through scales_off. A 64-row prefix therefore keeps the full
    // allocation base and scales_off, while n_out/n_out_padded describe the
    // prefix grid and logical-row guard. Restrict this proof to K=2048.
    const bool u3_prefix_slice = out_u4 != nullptr && out_u4->is_u3 && out_u4->asym_group == 0 &&
                                 out_u4->n_in == 2048 && q4_1->n_embd_ == 2048 &&
                                 head_rows > 0 && (head_rows % 64) == 0 &&
                                 head_rows < u3_full_padded_rows && u3_full_padded_rows == u3_full_rows &&
                                 out_u4->scales_off == gm::imma_u3_meta_off(2048, u3_full_padded_rows);
    const char* raw_head_env = std::getenv("HERD_MUSA_DF2_RAW_HEAD");
    const bool use_u3_head = out_u4 != nullptr && out_u4->is_u3 && out_u4->n_in == q4_1->n_embd_ &&
                                   out_u4->n_out == q4_1->n_vocab_ &&
                                   (head_rows == q4_1->n_vocab_ || u3_prefix_slice) &&
                                   !(raw_head_env && raw_head_env[0] == '1');
    const bool use_u3_head_final = use_u3_head;
    if ((!raw_head_env || raw_head_env[0] != '1') && out_u4 && out_u4->is_u3 && out_u4->n_in == q4_1->n_embd_ &&
        out_u4->n_out == q4_1->n_vocab_ && !use_u3_head_final) {
        std::fprintf(stderr,
                     "[herd-df2] head_rows=%lld cannot use the zero-copy U3 head "
                     "(full=%d padded=%d); using raw GGUF prefix head\n",
                     (long long)head_rows, u3_full_rows, u3_full_padded_rows);
    }

    const strata::TensorInfo* out_t = q4_1->gg_ ? q4_1->gg_->find("output.weight") : nullptr;
    size_t head_bytes = 0;
    const void* head_host = nullptr;
    if (!use_u3_head_final) {
        if (!q4_1->gg_ || !out_t) {
            std::fprintf(stderr, "[herd-df2] FATAL: output.weight tensor not found in GGUF for raw head bind\n");
            return false;
        }
        head_bytes = q4_1->home(*out_t).payload(*out_t);
        head_host = q4_1->home(*out_t).data(*out_t);
        if (!head_bytes || !head_host) {
            std::fprintf(stderr, "[herd-df2] FATAL: output.weight payload unavailable\n");
            return false;
        }
    }

    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    struct DevRestore {
        int dev;
        ~DevRestore() { (void)cudaSetDevice(dev); }
    } dr{prev_dev};

    (void)cudaSetDevice(1);
    auto st = std::make_unique<MusaDflash2SplitState>();
    st->owner = eng;
    st->e0 = q4_0;
    st->e1 = q4_1;
    const bool tap_attn_mix = musa_df2_tap_attn_mix_enabled();
    st->tap_attn_mix = tap_attn_mix;
    st->df2_head_bytes = head_bytes;

    const void* bind_head_ptr = nullptr;
    uint32_t bind_head_type = 14u;
    if (use_u3_head_final) {
        // Zero-copy U3_g256 head bind: reuse repacked q4_1->output_.p via musa_native_mmvq seam
        // (saves ~417 MiB GPU1 VRAM and cuts 7-row LM head from 42.5 ms to ~1.1 ms!).
        bind_head_ptr = q4_1->output_.p;
        bind_head_type = 14u; // Q6_K: passes native_mmvq_supported() and keeps il_on=false -> direct musa_native_mmvq
    } else {
        // Fallback: upload independent raw GGUF output.weight (never alias raw native_mmvq with non-U3 repacked bytes).
        if (cudaMalloc(&st->df2_head_dev, head_bytes) != cudaSuccess || !st->df2_head_dev) {
            (void)cudaGetLastError();
            std::fprintf(stderr, "[herd-df2] FATAL: cudaMalloc df2_head_dev (%zu B) failed\n", head_bytes);
            return false;
        }
        if (upload_pinned_h2d(st->df2_head_dev, head_host, head_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            (void)cudaFree(st->df2_head_dev);
            st->df2_head_dev = nullptr;
            std::fprintf(stderr, "[herd-df2] FATAL: cudaMemcpy df2_head_dev failed\n");
            return false;
        }
        bind_head_ptr = st->df2_head_dev;
        bind_head_type = out_t->type;
    }

    const bool want_fast_df2 = gm::musa_fast_dflash2_enabled();
    DFlash2Drafter::LoadOptions lopts{};
    const char* q_env = std::getenv("STRATA_POLY_DF2_QUANT");
    if (want_fast_df2) {
        // Minimize upstream DFlash2 shell footprint when MusaFastDflash2 serves all forward compute.
        lopts.quant = DFlash2Drafter::WeightQuant::kQ4_0;
        lopts.codebook_q4 = true;
    } else {
        lopts.quant = (q_env && q_env[0] != '\0') ? DFlash2Drafter::WeightQuant::kAuto
                                                  : DFlash2Drafter::WeightQuant::kQ8_0;
        lopts.codebook_q4 = false;
        if (const char* cb = std::getenv("STRATA_POLY_DF2_CB_Q4"); cb && cb[0] == '1') lopts.codebook_q4 = true;
    }
    lopts.target_n_layer = q4_1->n_layer_;
    lopts.target_n_embd = q4_1->n_embd_;
    lopts.target_n_vocab = q4_1->n_vocab_;

    // Wave X16-A: When MusaFastDflash2 handles all compute, load only 1 upstream DFlash2 shell by default
    // (avoids duplicating unused second shell VRAM & startup time; explicit HERD_MUSA_DFLASH2_SLOTS=2 still honored).
    int n_slots = (want_fast_df2 || eng->opt_.batch <= 0) ? 1 : 2;
    if (const char* sl_env = std::getenv("HERD_MUSA_DFLASH2_SLOTS"); sl_env && sl_env[0] != '\0') {
        if (sl_env[0] == '1' && sl_env[1] == '\0') n_slots = 1;
        else if (sl_env[0] == '2' && sl_env[1] == '\0') n_slots = 2;
        else {
            std::fprintf(stderr, "[herd-df2] FATAL: invalid HERD_MUSA_DFLASH2_SLOTS='%s' (expected 1|2)\n", sl_env);
            std::abort();
        }
    }
    for (int s = 0; s < n_slots; ++s) {
        auto d = std::make_unique<DFlash2Drafter>();
        std::string err;
        if (!d->load(dir, 1, err, lopts)) {
            std::fprintf(stderr, "[herd-df2] FATAL: DFlash2Drafter::load(slot=%d, \"%s\") failed: %s\n",
                         s, dir.c_str(), err.c_str());
            if (st->df2_head_dev) (void)cudaFree(st->df2_head_dev);
            st->df2_head_dev = nullptr;
            return false;
        }
        // Wave X17-A: Dual-card tap bounds guard: every tap_layer must live in GPU0 [q4_0->lo_, q4_0->hi_)
        // or GPU1 [q4_1->lo_, q4_1->hi_); taps on GPU0 are captured via musa_q4_layer_tail and piggybacked over DMA.
        const auto& taps = d->tap_layers();
        if (taps.empty()) {
            std::fprintf(stderr, "[herd-df2] FATAL: drafter loaded with empty tap_layers\n");
            if (st->df2_head_dev) (void)cudaFree(st->df2_head_dev);
            st->df2_head_dev = nullptr;
            return false;
        }
        for (int il : taps) {
            const int tap_il = tap_attn_mix ? (il + 1) : il;
            const bool in_model = (tap_il >= 0 && tap_il < q4_0->n_layer_ && tap_il < q4_1->n_layer_);
            const bool on_g0 = in_model && (tap_il >= q4_0->lo_ && tap_il < q4_0->hi_);
            const bool on_g1 = in_model && (tap_il >= q4_1->lo_ && tap_il < q4_1->hi_);
            if (!on_g0 && !on_g1) {
                std::fprintf(stderr,
                             "[herd-df2] FATAL: tap layer %d (tap_il=%d, mode=%s) is outside dual-card ranges "
                             "GPU0 [%d..%d) / GPU1 [%d..%d)\n",
                             il, tap_il, tap_attn_mix ? "attn_mix" : "hc_mean",
                             q4_0->lo_, q4_0->hi_ - 1, q4_1->lo_, q4_1->hi_ - 1);
                if (st->df2_head_dev) (void)cudaFree(st->df2_head_dev);
                st->df2_head_dev = nullptr;
                return false;
            }
        }
        Qwen4* q4_cap = q4_1;
        if (!d->bind_host_embed([q4_cap](int32_t tok, float* dst) {
                (void)q4_cap->input(tok, 0, dst);
            }, err)) {
            std::fprintf(stderr, "[herd-df2] FATAL: bind_host_embed failed: %s\n", err.c_str());
            (void)cudaFree(st->df2_head_dev);
            st->df2_head_dev = nullptr;
            return false;
        }
        if (!d->bind_head(bind_head_ptr, bind_head_type, int(head_rows), {}, err, q4_1->output_.scale)) {
            std::fprintf(stderr, "[herd-df2] FATAL: bind_head failed: %s\n", err.c_str());
            if (st->df2_head_dev) (void)cudaFree(st->df2_head_dev);
            st->df2_head_dev = nullptr;
            return false;
        }
        const int max_d = std::max(1, std::min(d->block_size() - 1, eng->opt_.window - 1));
        d->set_max_drafts(max_d);
        const char* df2_g = std::getenv("STRATA_POLY_DF2_GRAPH");
        // Default OFF on MTT S80 (mp_21): capturing 9 DFlash-2 graphs consumes >1 GiB VRAM and can OOM
        // on 16 GiB GPU1 alongside 21 Qwen4 U4 layers; opt in via STRATA_POLY_DF2_GRAPH=1.
        if (!df2_g || df2_g[0] != '1') d->set_graphs_enabled(false);
        if (!d->prepare(d->landing(), err)) {
            std::string err2;
            std::fprintf(stderr, "[herd-df2] prepare(graphs) slot=%d failed (%s); falling back to eager mode\n",
                         s, err.c_str());
            d->set_graphs_enabled(false);
            if (!d->prepare(d->landing(), err2)) {
                std::fprintf(stderr, "[herd-df2] FATAL: prepare(eager, slot=%d) failed: %s\n", s, err2.c_str());
                (void)cudaFree(st->df2_head_dev);
                st->df2_head_dev = nullptr;
                return false;
            }
        }
        st->slots[s] = std::move(d);
    }

    q4_1->df2_ = std::move(st->slots[0]);
    q4_1->df2_tap_slot_.assign(size_t(q4_1->n_layer_), -1);
    st->g0_tap_slot.assign(size_t(q4_0->n_layer_), -1);
    st->g0_tap_local.assign(size_t(q4_0->n_layer_), -1);
    st->g0_slot_ids.clear();
    const auto& taps = q4_1->df2_->tap_layers();
    MusaDf2AttnTapTable g0_attn_tab{};
    MusaDf2AttnTapTable g1_attn_tab{};
    if (tap_attn_mix) {
        if (int(taps.size()) > 8) {
            std::fprintf(stderr, "[herd-df2] FATAL: attn_mix supports at most 8 tap layers, got %zu\n",
                         taps.size());
            q4_1->df2_.reset();
            if (st->df2_head_dev) (void)cudaFree(st->df2_head_dev);
            st->df2_head_dev = nullptr;
            return false;
        }
        g0_attn_tab.owner_e1 = q4_1;
        g0_attn_tab.split_st = st.get();
        g0_attn_tab.is_gpu0 = true;
        g0_attn_tab.n_taps = int(taps.size());
        g1_attn_tab.owner_e1 = q4_1;
        g1_attn_tab.split_st = st.get();
        g1_attn_tab.is_gpu0 = false;
        g1_attn_tab.n_taps = int(taps.size());
    }
    for (int s = 0; s < int(taps.size()); ++s) {
        const int il = taps[size_t(s)];
        const int tap_il = tap_attn_mix ? (il + 1) : il;
        if (tap_il >= q4_1->lo_ && tap_il < q4_1->hi_ && tap_il >= 0 && tap_il < q4_1->n_layer_) {
            if (tap_attn_mix) {
                // Leave q4_1->df2_tap_slot_ all -1 so upstream Qwen4::layer_tail never overwrites with hc_mean.
                g1_attn_tab.entries[g1_attn_tab.count++] = {&q4_1->blocks_[size_t(tap_il)].hc_attn, s, -1};
            } else {
                q4_1->df2_tap_slot_[size_t(tap_il)] = s;
            }
        } else if (tap_il >= q4_0->lo_ && tap_il < q4_0->hi_ && tap_il >= 0 && tap_il < q4_0->n_layer_) {
            const int lk = int(st->g0_slot_ids.size());
            st->g0_tap_slot[size_t(tap_il)] = s;
            st->g0_tap_local[size_t(tap_il)] = lk;
            st->g0_slot_ids.push_back(s);
            if (tap_attn_mix) {
                g0_attn_tab.entries[g0_attn_tab.count++] = {&q4_0->blocks_[size_t(tap_il)].hc_attn, s, lk};
            }
        }
    }
    st->g0_n_taps = int(st->g0_slot_ids.size());
    g0_attn_tab.g0_n_taps = st->g0_n_taps;
    if (st->g0_n_taps > 0) {
        if (!gm::sym_pp_enabled_by_env() || !gm::sym_pp_init_runtime(/*with_ep2=*/false)) {
            std::fprintf(stderr,
                         "[herd-df2] FATAL: %d tap layer(s) reside on GPU0 [%d..%d), requiring "
                         "HERD_MUSA_SYM_PP=1 (or use --layer-split <= %d so all taps reside on GPU1)\n",
                         st->g0_n_taps, q4_0->lo_, q4_0->hi_ - 1, taps[0]);
            q4_1->df2_.reset();
            if (st->df2_head_dev) (void)cudaFree(st->df2_head_dev);
            st->df2_head_dev = nullptr;
            return false;
        }
        const size_t g0_bytes = size_t(DFlash2Drafter::kMaxRows) * size_t(st->g0_n_taps) *
                                size_t(q4_0->n_embd_) * sizeof(float);
        int cur_dev = 0;
        (void)cudaGetDevice(&cur_dev);
        (void)cudaSetDevice(0);
        if (cudaMalloc(&st->d_g0_tap_cur, g0_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            (void)cudaSetDevice(cur_dev);
            std::fprintf(stderr, "[herd-df2] FATAL: cudaMalloc GPU0 tap staging (%zu B) failed\n", g0_bytes);
            q4_1->df2_.reset();
            if (st->df2_head_dev) (void)cudaFree(st->df2_head_dev);
            st->df2_head_dev = nullptr;
            return false;
        }
        (void)cudaSetDevice(cur_dev);
    }
    const size_t tap_floats = size_t(q4_1->df2_->n_taps()) * size_t(q4_1->n_embd_);
    q4_1->h_df2_ring_ = static_cast<float*>(q4_1->hmalloc(size_t(Qwen4::kDf2Ring) * tap_floats * sizeof(float),
                                                          "DFlash2 prompt tap ring"));
    q4_1->d_df2_stage_ = static_cast<float*>(q4_1->dmalloc(size_t(Qwen4::kDf2StageRows) * tap_floats * sizeof(float),
                                                            "DFlash2 prompt tap stage"));
    q4_1->d_df2_backup_ = static_cast<float*>(q4_1->dmalloc(
        size_t(DFlash2Drafter::kMaxRows) * tap_floats * sizeof(float), "DFlash2 landing backup"));
    st->df2_backup_slots[0] = static_cast<float*>(q4_1->dmalloc(
        size_t(DFlash2Drafter::kMaxRows) * tap_floats * sizeof(float), "DFlash2 landing backup slot 0"));
    st->df2_backup_slots[1] = static_cast<float*>(q4_1->dmalloc(
        size_t(DFlash2Drafter::kMaxRows) * tap_floats * sizeof(float), "DFlash2 landing backup slot 1"));
    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
        (void)cudaGetLastError();
        q4_1->df2_.reset();
        st->slots[0].reset();
        st->slots[1].reset();
        if (st->df2_head_dev) {
            (void)cudaFree(st->df2_head_dev);
            st->df2_head_dev = nullptr;
        }
        if (st->d_g0_tap_cur) {
            (void)cudaSetDevice(0);
            if (st->e0 && st->e0->st_) {
                (void)cudaStreamSynchronize(static_cast<cudaStream_t>(st->e0->st_));
            }
            (void)cudaFree(st->d_g0_tap_cur);
            st->d_g0_tap_cur = nullptr;
            (void)cudaSetDevice(1);
        }
        std::fprintf(stderr, "[herd-df2] FATAL: cudaEventCreateWithFlags for tap event failed\n");
        return false;
    }
    q4_1->ev_df2_tap_ = ev;
    q4_1->df2_pending_pos0_ = 0;
    q4_1->df2_pending_n_ = 0;
    q4_1->df2_row_off_ = 0;
    q4_1->df2_in_replay_ = false;
    q4_1->df2_ring_dirty_ = false;

    // Enable block-diffusion drafting on e1 and mirror state on e0 (0 upstream edits).
    q4_1->draft_ = false;
    q4_1->block_layer_ = false;
    q4_1->block_guess_ = true;
    // DF2 dual-stream beat loop requires !e0.block_guess_ (entry gate below and
    // batch-copy musa_dual_batch_mtp_enabled DF2 allowance). B=1 is unaffected:
    // guesses_at_once()/drafts() on a split owner delegate to next_ (e1), and
    // card_rows() was already sized at load time before this init runs.
    {
        const char* df2_dual_env = std::getenv("HERD_MUSA_DF2_DUAL");
        const bool df2_dual_on = df2_dual_env && df2_dual_env[0] == '1' && df2_dual_env[1] == '\0';
        if (!df2_dual_on) eng->block_guess_ = true;
    }
    if (!q4_1->h_block_) {
        q4_1->h_block_ = static_cast<Likeliest*>(
            q4_1->hmalloc(size_t(DFlash2Drafter::kMaxDrafts) * sizeof(Likeliest), "DFlash2 e1 h_block"));
    }
    if (!eng->h_block_) {
        eng->h_block_ = static_cast<Likeliest*>(
            eng->hmalloc(size_t(DFlash2Drafter::kMaxDrafts) * sizeof(Likeliest), "DFlash2 e0 h_block"));
    }

    // Ensure full_snaps for both cards: wlen up to 8 (7 snaps) so keep(n) never triggers slow replay.
    const int need_snaps = std::max(1, std::min(7, eng->opt_.window - 1));
    auto ensure_full_snaps = [&](Qwen4* q, int dev) {
        if (!q || q->rec_n_ <= 0 || q->snap_places_ >= need_snaps) return;
        (void)cudaSetDevice(dev);
        float* ns = static_cast<float*>(
            q->dmalloc(size_t(need_snaps) * size_t(q->rec_n_) * sizeof(float), "DFlash2 full snaps"));
        q->snap_ = ns;
        q->snap_at_ = ns;
        q->snap_places_ = need_snaps;
        q->full_snaps_ = true;
    };
    ensure_full_snaps(q4_0, 0);
    ensure_full_snaps(q4_1, 1);

    if (want_fast_df2) {
        auto fdf2 = std::make_unique<gm::MusaFastDflash2>();
        std::string ferr;
        Qwen4* q4_cap = q4_1;
        if (fdf2->load(dir, 1, ferr) &&
            fdf2->bind_host_embed([q4_cap](int32_t tok, float* dst) {
                (void)q4_cap->input(tok, 0, dst);
            }, ferr) &&
            fdf2->bind_head(bind_head_ptr, bind_head_type, int64_t(head_rows), q4_1->output_.scale, ferr)) {
            st->fast_df2 = std::move(fdf2);
            // DF2-DUAL C3: second per-slot FastDF2 instance sharing the master's
            // weights (independent tap/KV state). Clone failure is fatal here:
            // silently continuing single-slot while marking the split active
            // would fake dual-slot readiness to the DF2 tiktok gate.
            auto fdf2_1 = std::make_unique<gm::MusaFastDflash2>();
            std::string cerr;
            if (!fdf2_1->clone_shared_weights_from(*st->fast_df2, cerr)) {
                std::fprintf(stderr,
                             "[herd-df2] FATAL: second FastDF2 slot clone_shared_weights_from failed (%s); "
                             "refusing to mark split active single-slot\n",
                             cerr.c_str());
                st->fast_df2->release();
                st->fast_df2.reset();
                if (st->df2_head_dev) (void)cudaFree(st->df2_head_dev);
                st->df2_head_dev = nullptr;
                return false;
            }
            st->fast_df2_1 = std::move(fdf2_1);
        } else {
            std::fprintf(stderr,
                         "[herd-fast-df2] WARNING: MusaFastDflash2 init failed (%s); falling back to upstream DFlash2Drafter\n",
                         ferr.c_str());
        }
    }

    std::fprintf(stderr,
                 "[herd-df2] loaded %d-slot DFlash-2 on GPU1 (dir=%s, layers=%d, block=%d, taps=%d, g0_taps=%d, "
                 "tap_mode=%s, max_drafts=%d, window=%d, head=%s, head_rows=%lld/%lld, head_bytes=%zu, full_snaps=%d, fast_imma=%d, fast_vram_mb=%.1f)\n",
                 n_slots, dir.c_str(), q4_1->df2_->config().num_layers, q4_1->df2_->block_size(),
                 q4_1->df2_->n_taps(), st->g0_n_taps, tap_attn_mix ? "attn_mix" : "hc_mean",
                 q4_1->df2_->max_drafts(), eng->opt_.window,
                 use_u3_head_final ? "U3_g256" : "raw_gguf", (long long)head_rows, (long long)q4_1->n_vocab_, head_bytes, need_snaps,
                 st->fast_df2 ? 1 : 0, st->fast_df2 ? double(st->fast_df2->vram_bytes()) / (1024.0 * 1024.0) : 0.0);
    st->active = true;
    const bool has_g0_taps = (st->g0_n_taps > 0);
    {
        std::lock_guard<std::mutex> lk(musa_dflash2_split_mu());
        musa_dflash2_split_map()[eng] = std::move(st);
    }
    if (tap_attn_mix) {
        if (g1_attn_tab.count > 0) musa_df2_attn_tap_register(q4_1, g1_attn_tab);
        if (g0_attn_tab.count > 0) musa_df2_attn_tap_register(q4_0, g0_attn_tab);
    }
    if (has_g0_taps) {
        g_df2_crosstap_count.fetch_add(1, std::memory_order_release);
    }
    return true;
}

void musa_dflash2_single_gpu_setup_attn_tap(Engine* eng) noexcept {
    if (!eng || eng->next_) return;
    auto* q4 = dynamic_cast<Qwen4*>(eng);
    if (!q4 || !q4->df2_) return;
    if (!musa_df2_tap_attn_mix_enabled()) return;
    const auto& taps = q4->df2_->tap_layers();
    if (taps.empty() || int(taps.size()) > 8) {
        std::fprintf(stderr, "[herd-df2] FATAL: single-GPU attn_mix unsupported tap count %zu\n", taps.size());
        std::abort();
    }
    MusaDf2AttnTapTable tab{};
    tab.owner_e1 = q4;
    tab.split_st = nullptr;
    tab.is_gpu0 = false;
    tab.n_taps = int(taps.size());
    for (int s = 0; s < int(taps.size()); ++s) {
        const int tap_il = taps[size_t(s)] + 1;
        if (tap_il < 0 || tap_il >= q4->n_layer_ || tap_il >= int(q4->blocks_.size())) {
            std::fprintf(stderr,
                         "[herd-df2] FATAL: single-GPU attn_mix tap_il=%d (from il=%d) out of range [0, %d)\n",
                         tap_il, taps[size_t(s)], q4->n_layer_);
            std::abort();
        }
        tab.entries[tab.count++] = {&q4->blocks_[size_t(tap_il)].hc_attn, s, -1};
    }
    // Clear upstream df2_tap_slot_ so Qwen4::layer_tail never overwrites with hc_mean.
    q4->df2_tap_slot_.assign(size_t(q4->n_layer_), -1);
    musa_df2_attn_tap_register(q4, tab);
    std::fprintf(stderr, "[herd-df2] single-GPU tap_mode=attn_mix (%d taps shifted +1)\n", tab.count);
}

void musa_q4_layer_tail(Qwen4* self, Layer& L, int il, int n) {
    original_q4_layer_tail(self, L, il, n);
    if (g_df2_crosstap_count.load(std::memory_order_relaxed) == 0 || !self || self->df2_ != nullptr) return;
    if (self->rows_of_ || self->in_step_ || n <= 0) return;
    MusaDflash2SplitState* st = musa_dflash2_split_lookup(self);
    if (!st || st->g0_n_taps <= 0 || !st->e1 || !st->e1->df2_) return;
    if (st->tap_attn_mix) return;
    if (il < 0 || il >= int(st->g0_tap_local.size())) return;
    const int local_k = st->g0_tap_local[size_t(il)];
    if (local_k < 0) return;
    const int global_slot = st->g0_tap_slot[size_t(il)];
    if (global_slot < 0) return;

    const int N = self->n_embd_;
    if (!self->in_read_ && self->df2_row_off_ + n <= DFlash2Drafter::kMaxRows) {
        if (!st->d_g0_tap_cur) return;
        float* dst = st->d_g0_tap_cur +
                     (size_t(self->df2_row_off_) * size_t(st->g0_n_taps) + size_t(local_k)) * size_t(N);
        DFlash2Drafter::tap_hc_mean(self->r_, dst, int64_t(st->g0_n_taps) * int64_t(N),
                                    N, self->hc_, n, self->st_);
    } else if (!self->recording_ && self->gr_gate_ && st->e1->h_df2_ring_) {
        const int nt = st->e1->df2_->n_taps();
        DFlash2Drafter::tap_hc_mean(self->r_, self->gr_gate_, int64_t(N), N, self->hc_, n, self->st_);
        const size_t dpitch = size_t(nt) * size_t(N) * sizeof(float);
        const size_t spitch = size_t(N) * sizeof(float);
        const int64_t p0 = self->pos_;
        int off = 0;
        while (off < n) {
            const int rslot = int((p0 + off) % Qwen4::kDf2Ring);
            const int m = std::min(n - off, Qwen4::kDf2Ring - rslot);
            float* dst = st->e1->h_df2_ring_ +
                         (size_t(rslot) * size_t(nt) + size_t(global_slot)) * size_t(N);
            const float* src = self->gr_gate_ + size_t(off) * size_t(N);
            if (cudaMemcpy2DAsync(dst, dpitch, src, spitch, spitch, size_t(m),
                                  cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(self->st_)) != cudaSuccess) {
                (void)cudaGetLastError();
                throw std::runtime_error("MusaDflash2 GPU0 tap d2h failed");
            }
            off += m;
        }
        st->g0_ring_dirty = true;
    }
}

static gm::MusaFastDflash2* musa_df2_route_for(Qwen4* self, MusaDflash2SplitState* st) {
    if (!self || !st || !st->fast_df2) return nullptr;
    gm::MusaFastDflash2* fast_df2_route = st->fast_df2.get();
    const char* dual = std::getenv("HERD_MUSA_DF2_DUAL");
    const bool dual_on = dual && dual[0] == '1' && dual[1] == '\0';
    if (dual_on && st->fast_df2_1) {
        // Never register staging seq 0 in df2_seq_owner[0..1], or a subsequent BGEN(seq1, seq2) loses a slot.
        if (self->bound_ == 0) return st->seq0_solo_active ? st->fast_df2.get() : nullptr;
        const int df2_slot = musa_df2_slot_for_seq(st, self->bound_, true);
        if (df2_slot < 0) return nullptr;
        if (st->df2_owner_poison[df2_slot]) return nullptr;
        if (df2_slot == 1) fast_df2_route = st->fast_df2_1.get();
    }
    return fast_df2_route;
}

static void musa_df2_adopt_gpu0_ring(Qwen4* self, MusaDflash2SplitState* st) {
    if (!st || !st->g0_ring_dirty) return;
    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    (void)cudaSetDevice(0);
    if (st->e0 && st->e0->st_) {
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(st->e0->st_));
    }
    (void)cudaSetDevice(prev_dev);
    st->g0_ring_dirty = false;
    if (self) self->df2_ring_dirty_ = true;
}

static void musa_df2_flush_pending_fast(Qwen4* self, MusaDflash2SplitState* st,
                                        gm::MusaFastDflash2* route, int64_t boundary_pos,
                                        const char* err_prefix) {
    (void)st;
    if (!self || !self->df2_ || self->df2_pending_n_ <= 0) return;
    if (!route) {
        self->df2_pending_n_ = 0;
        return;
    }
    const int64_t pending_end = self->df2_pending_pos0_ + self->df2_pending_n_;
    if (pending_end <= boundary_pos) {
        std::string err;
        if (self->ev_df2_tap_) {
            (void)cudaStreamWaitEvent(static_cast<cudaStream_t>(route->stream()),
                                      (cudaEvent_t) self->ev_df2_tap_, 0);
        }
        if (!route->context(self->df2_->landing(), self->df2_pending_n_,
                            self->df2_pending_pos0_, route->stream(), err)) {
            throw std::runtime_error(std::string(err_prefix) + err);
        }
    }
    self->df2_pending_n_ = 0;
}

static void musa_df2_upload_ring_fast(Qwen4* self, gm::MusaFastDflash2* route,
                                      int64_t pos0, int64_t n) {
    if (!self || !route || !self->df2_ || n <= 0 || !self->df2_ring_dirty_) return;
    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(self->st_));
    std::string err;
    const size_t tap_floats = size_t(self->df2_->n_taps()) * size_t(self->n_embd_);
    const auto& cfg = route->config();
    const int64_t keep = cfg.use_sliding_window ? int64_t(cfg.sliding_window) : int64_t(Qwen4::kDf2Ring);
    const int64_t end = pos0 + n;
    int64_t cur = std::max(pos0, end - keep);
    while (cur < end) {
        const int rslot = int(cur % Qwen4::kDf2Ring);
        const int m = int(std::min<int64_t>({int64_t(Qwen4::kDf2StageRows), end - cur,
                                             int64_t(Qwen4::kDf2Ring - rslot)}));
        if (upload_pinned_h2d(self->d_df2_stage_, self->h_df2_ring_ + size_t(rslot) * tap_floats,
                              size_t(m) * tap_floats * sizeof(float)) != cudaSuccess) {
            throw std::runtime_error("MusaFastDflash2 ring stage h2d failed");
        }
        if (!route->context(self->d_df2_stage_, m, cur, route->stream(), err)) {
            throw std::runtime_error("MusaFastDflash2 prefill context failed: " + err);
        }
        cur += m;
    }
    self->df2_ring_dirty_ = false;
}

void musa_q4_on_read_done(Qwen4* self, int64_t pos0, int n) {
    MusaDflash2SplitState* st = musa_dflash2_split_lookup_by_e1(self);
    if (st && st->g0_ring_dirty) musa_df2_adopt_gpu0_ring(self, st);
    if (!st || !st->fast_df2 || !self || !self->df2_ || n <= 0) {
        original_q4_on_read_done(self, pos0, n);
        return;
    }
    if (musa_df2_dual_stage_active(self, st)) {
        if (self->df2_ring_dirty_) {
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(self->st_));
            self->df2_ring_dirty_ = false;
        }
        if (self->df2_pending_n_ > 0) self->df2_pending_n_ = 0;
        musa_df2_record_stage_range(st, pos0, int64_t(n));
        return;
    }
    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    (void)cudaSetDevice(1);
    struct DevRestore {
        int dev;
        ~DevRestore() { (void)cudaSetDevice(dev); }
    } dr{prev_dev};
    std::string err;
    // Wave DF2-DUAL: route prompt taps through the persistent seq owner table
    // shared with the beat loop. DF2_DUAL off keeps the legacy master-only
    // behavior bit-identical.
    gm::MusaFastDflash2* fast_df2_route = st->fast_df2.get();
    {
        const char* dual_env = std::getenv("HERD_MUSA_DF2_DUAL");
        const bool dual_on = dual_env && dual_env[0] == '1' && dual_env[1] == '\0';
        if (dual_on && st->fast_df2_1) {
            const int df2_slot = musa_df2_slot_for_seq(st, self->bound_, true);
            if (df2_slot < 0) {
                self->df2_pending_n_ = 0;
                return;
            }
            if (st->df2_owner_poison[df2_slot]) {
                self->df2_pending_n_ = 0;
                return;
            }
            if (df2_slot == 1) fast_df2_route = st->fast_df2_1.get();
        }
    }
    if (self->df2_pending_n_ > 0) {
        // Wave DF2-DUAL C4: pending contiguity guard — flush the pending tap block
        // only when its interval [df2_pending_pos0_, +n_) ends at or before this read
        // chunk (pending_end <= pos0). The normal adjacent case (pending_end == pos0)
        // flushes exactly as before; a rewound/stale pending block (end > pos0, e.g.
        // after keep-truncate rollback) is dropped without context() ingestion,
        // mirroring musa_q4_guess_block below.
        const int64_t pending_end = self->df2_pending_pos0_ + self->df2_pending_n_;
        const bool pending_continuity_ok = (pending_end <= pos0);
        if (pending_continuity_ok) {
            if (self->ev_df2_tap_) {
                (void)cudaStreamWaitEvent(static_cast<cudaStream_t>(fast_df2_route->stream()),
                                          (cudaEvent_t) self->ev_df2_tap_, 0);
            }
            if (!fast_df2_route->context(self->df2_->landing(), self->df2_pending_n_, self->df2_pending_pos0_,
                                         fast_df2_route->stream(), err)) {
                throw std::runtime_error("MusaFastDflash2 pending context failed: " + err);
            }
        }
        self->df2_pending_n_ = 0;
    }
    if (self->df2_ring_dirty_) {
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(self->st_));
        const size_t tap_floats = size_t(self->df2_->n_taps()) * size_t(self->n_embd_);
        const auto& cfg = fast_df2_route->config();
        const int64_t keep = cfg.use_sliding_window ? int64_t(cfg.sliding_window) : int64_t(Qwen4::kDf2Ring);
        const int64_t end = pos0 + int64_t(n);
        int64_t cur = std::max(pos0, end - keep);
        while (cur < end) {
            const int rslot = int(cur % Qwen4::kDf2Ring);
            const int m = int(std::min<int64_t>({int64_t(Qwen4::kDf2StageRows), end - cur,
                                                 int64_t(Qwen4::kDf2Ring - rslot)}));
            if (upload_pinned_h2d(self->d_df2_stage_, self->h_df2_ring_ + size_t(rslot) * tap_floats,
                                  size_t(m) * tap_floats * sizeof(float)) != cudaSuccess) {
                throw std::runtime_error("MusaFastDflash2 ring stage h2d failed");
            }
            if (!fast_df2_route->context(self->d_df2_stage_, m, cur, fast_df2_route->stream(), err)) {
                throw std::runtime_error("MusaFastDflash2 prefill context failed: " + err);
            }
            cur += m;
        }
        self->df2_ring_dirty_ = false;
    }
}

void musa_q4_on_eval_done(Qwen4* self, int64_t pos0, int n) {
    MusaDflash2SplitState* st = musa_dflash2_split_lookup_by_e1(self);
    const bool was_g0_scattered = (st != nullptr) ? std::exchange(st->g0_eval_scattered, false) : false;
    // Capture before adopt clears st->g0_ring_dirty: true means this eval's
    // GPU0 taps (read path, n <= kMaxRows) were already D2H'd into
    // h_df2_ring_ by musa_q4_layer_tail, so landing's GPU0 columns and
    // d_g0_tap_cur are stale and must not overwrite the ring.
    const bool g0_ring_before = (st && st->g0_ring_dirty);
    const bool g1_ring_before = (self && self->df2_ring_dirty_);
    if (st && st->g0_ring_dirty) musa_df2_adopt_gpu0_ring(self, st);
    if (!st || !st->fast_df2 || !self || !self->df2_ || n <= 0) {
        original_q4_on_eval_done(self, pos0, n);
        return;
    }
    if (musa_df2_dual_stage_active(self, st)) {
        int stage_dev = 0;
        (void)cudaGetDevice(&stage_dev);
        (void)cudaSetDevice(1);
        if (!self->in_read_) {
            const bool landing_taps = (n <= gm::MusaFastDflash2::kMaxRows);
            if (landing_taps) {
                if (g0_ring_before) {
                    if (!musa_df2_stage_landing_to_ring(self, pos0, n, st)) st->df2_stage_error = true;
                } else {
                    if (!musa_df2_stage_landing_to_ring(self, pos0, n)) st->df2_stage_error = true;
                    if (!musa_df2_stage_gpu0_eval_taps(st, pos0, n)) st->df2_stage_error = true;
                }
                musa_df2_record_stage_range(st, pos0, int64_t(n));
            } else if ((st->g0_n_taps < self->df2_->n_taps() ? g1_ring_before : true) &&
                       (st->g0_n_taps == 0 || g0_ring_before)) {
                // eval_all_logits / large eval (n > kMaxRows) bypasses landing() and D2H-writes h_df2_ring_ directly.
                if (g1_ring_before) {
                    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(self->st_));
                    self->df2_ring_dirty_ = false;
                }
                musa_df2_record_stage_range(st, pos0, int64_t(n));
            } else {
                // n > kMaxRows bypassed both landing and host ring D2H: do not advance valid_hi!
                st->df2_stage_error = true;
            }
        } else {
            musa_df2_record_stage_range(st, pos0, int64_t(n));
        }
        self->df2_pending_n_ = 0;
        (void)cudaSetDevice(stage_dev);
        return;
    }
    if (!was_g0_scattered && !g0_ring_before && !self->in_read_ &&
        n <= DFlash2Drafter::kMaxRows && st->g0_n_taps > 0 && st->d_g0_tap_cur) {
        if (!musa_df2_scatter_fallback_g0_eval_to_landing(self, st, n)) {
            std::fprintf(stderr, "[herd-df2] FATAL: fallback eval GPU0 tap scatter to landing failed\n");
            std::abort();
        }
    }
    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    (void)cudaSetDevice(1);
    struct DevRestore {
        int dev;
        ~DevRestore() { (void)cudaSetDevice(dev); }
    } dr{prev_dev};
    gm::MusaFastDflash2* route = musa_df2_route_for(self, st);
    if (!route) {
        self->df2_pending_n_ = 0;
        return;
    }
    if (self->df2_pending_n_ > 0) {
        musa_df2_flush_pending_fast(self, st, route, pos0,
                                    "MusaFastDflash2 eval pending context failed: ");
    }
    if (self->df2_ring_dirty_) {
        musa_df2_upload_ring_fast(self, route, pos0, n);
    } else {
        (void)cudaEventRecord(static_cast<cudaEvent_t>(self->ev_df2_tap_),
                              static_cast<cudaStream_t>(self->st_));
        self->df2_pending_pos0_ = pos0;
        self->df2_pending_n_ = n;
    }
}

void musa_q4_begin_step(Qwen4* self, const int32_t* tokens, int n) {
    MusaDflash2SplitState* st = musa_dflash2_split_lookup_by_e1(self);
    if (st && st->fast_df2 && self && self->df2_ && !self->df2_in_replay_ &&
        !musa_df2_dual_stage_active(self, st) && self->df2_pending_n_ > 0) {
        int prev_dev = 0;
        (void)cudaGetDevice(&prev_dev);
        (void)cudaSetDevice(1);
        struct DevRestore {
            int dev;
            ~DevRestore() { (void)cudaSetDevice(dev); }
        } dr{prev_dev};
        gm::MusaFastDflash2* route = musa_df2_route_for(self, st);
        musa_df2_flush_pending_fast(self, st, route, self->pos_,
                                    "MusaFastDflash2 begin_step pending context failed: ");
    }
    original_q4_begin_step(self, tokens, n);
}

void musa_q4_guess_block(Qwen4* self, int32_t token) {
    MusaDflash2SplitState* st = musa_dflash2_split_lookup_by_e1(self);
    if (!st || !st->fast_df2 || !self || !self->df2_) {
        original_q4_guess_block(self, token);
        return;
    }
    if (musa_df2_dual_stage_active(self, st)) {
        // main.cpp rewrites BGEN as GEN 1 (never calls guess_block), so reaching
        // guess_block with bound_==0 proves we are in solo GEN (max_new >= 2).
        if (self->pos_ <= 0 || st->df2_stage_error) {
            self->block_n_ = 0;
            return;
        }
        int sdev = 0;
        (void)cudaGetDevice(&sdev);
        (void)cudaSetDevice(1);
        if (!st->seq0_solo_active || self->pos_ < st->seq0_last_pos) {
            st->fast_df2->reset();
            st->df2_seq_owner[0] = -1;
            st->df2_owner_poison[0] = false;
            const auto& cfg = st->fast_df2->config();
            const int64_t keep_win = cfg.use_sliding_window ? int64_t(cfg.sliding_window) : int64_t(Qwen4::kDf2Ring);
            const int64_t end = self->pos_;
            const int64_t rstart = std::max<int64_t>(0, end - keep_win);
            if (st->df2_ring_seq0_valid_hi < end || (end - rstart) > Qwen4::kDf2Ring ||
                !musa_df2_replay_ring_range(self, st->fast_df2.get(), rstart, end)) {
                (void)cudaSetDevice(sdev);
                self->block_n_ = 0;
                return;
            }
            st->seq0_solo_active = true;
            st->seq0_last_pos = end;
            self->df2_pending_n_ = 0;
        } else if (self->df2_pending_n_ <= 0 && self->pos_ > st->seq0_last_pos) {
            const int64_t end = self->pos_;
            const int64_t rstart = st->seq0_last_pos;
            if (st->df2_ring_seq0_valid_hi < end || (end - rstart) > Qwen4::kDf2Ring ||
                !musa_df2_replay_ring_range(self, st->fast_df2.get(), rstart, end)) {
                (void)cudaSetDevice(sdev);
                self->block_n_ = 0;
                return;
            }
            st->seq0_last_pos = end;
            self->df2_pending_n_ = 0;
        }
        (void)cudaSetDevice(sdev);
    }
    self->block_n_ = 0;
    const int room = int(std::min<int64_t>(int64_t(self->opt_.window - 1), self->opt_.max_context - self->pos_ - 1));
    gm::MusaFastDflash2* route =
        (musa_df2_dual_stage_active(self, st) && st->seq0_solo_active)
            ? st->fast_df2.get()
            : musa_df2_route_for(self, st);
    if (!route) {
        self->block_n_ = 0;
        return;
    }
    const int nd = std::min(room, route->config().block_size - 1);
    if (nd < 1) return;

    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    (void)cudaSetDevice(1);
    struct DevRestore {
        int dev;
        ~DevRestore() { (void)cudaSetDevice(dev); }
    } dr{prev_dev};

    int n_new = 0;
    int64_t pos0 = self->pos_;
    const float* taps = nullptr;
    if (self->df2_pending_n_ > 0) {
        const int64_t pending_end = self->df2_pending_pos0_ + self->df2_pending_n_;
        if (pending_end == self->pos_) {
            if (self->ev_df2_tap_) {
                (void)cudaStreamWaitEvent(static_cast<cudaStream_t>(route->stream()),
                                          (cudaEvent_t) self->ev_df2_tap_, 0);
            }
            if (self->df2_pending_n_ <= gm::MusaFastDflash2::kMaxRows) {
                n_new = self->df2_pending_n_;
                pos0 = self->df2_pending_pos0_;
                taps = self->df2_->landing();
            } else {
                std::string context_err;
                if (!route->context(self->df2_->landing(), self->df2_pending_n_,
                                    self->df2_pending_pos0_, route->stream(), context_err)) {
                    throw std::runtime_error("MusaFastDflash2: chunked pending context failed: " + context_err);
                }
                n_new = 0;
                pos0 = self->pos_;
                taps = nullptr;
            }
        }
        self->df2_pending_n_ = 0;
    }
    int32_t toks[gm::MusaFastDflash2::kMaxDrafts] = {};
    float probs[gm::MusaFastDflash2::kMaxDrafts] = {};
    std::string err;
    if (!route->draft(taps, n_new, pos0, token, nd, toks, probs, route->stream(), err)) {
        throw std::runtime_error("MusaFastDflash2 draft failed: " + err);
    }
    if (musa_df2_dual_stage_active(self, st) && st->seq0_solo_active) {
        st->seq0_last_pos = self->pos_;
    }
    for (int i = 0; i < nd; ++i) {
        self->h_block_[i].token = toks[i];
        self->h_block_[i].prob = probs[i];
    }
    self->block_n_ = nd;
}

void musa_q4_on_reset(Qwen4* self) {
    if (MusaDflash2SplitState* st = musa_dflash2_split_lookup_by_e1(self)) {
        if (musa_df2_dual_env_on() && st->fast_df2_1 && self) {
            st->g0_ring_dirty = false;
            st->prompt_seq0 = -1;
            st->df2_stage_lo = -1;
            st->df2_stage_hi = -1;
            st->df2_stage_from = -1;
            st->df2_stage_error = false;
            if (self->bound_ != 0) {
                const int slot = musa_df2_slot_for_seq(st, self->bound_, false);
                if (slot == 0 && st->fast_df2) st->fast_df2->reset();
                else if (slot == 1 && st->fast_df2_1) st->fast_df2_1->reset();
                if (slot >= 0 && slot < 2) {
                    st->df2_owner_poison[slot] = false;
                    st->df2_seq_owner[slot] = -1;
                }
            } else {
                st->seq0_solo_active = false;
                st->seq0_last_pos = -1;
                st->df2_ring_seq0_valid_hi = 0;
            }
        } else {
            st->g0_ring_dirty = false;
            st->prompt_seq0 = -1;
            st->df2_seq_owner[0] = -1;
            st->df2_seq_owner[1] = -1;
            st->df2_stage_lo = -1;
            st->df2_stage_hi = -1;
            st->df2_stage_from = -1;
            st->df2_stage_error = false;
            st->seq0_solo_active = false;
            st->seq0_last_pos = -1;
            st->df2_ring_seq0_valid_hi = 0;
            st->df2_owner_poison[0] = false;
            st->df2_owner_poison[1] = false;
            if (st->fast_df2) st->fast_df2->reset();
            if (st->fast_df2_1) st->fast_df2_1->reset();
        }
    }
    original_q4_on_reset(self);
}

void musa_q4_on_copy_seq(Qwen4* self, int from, int to) {
    if (self) {
        MusaDflash2SplitState* st = musa_dflash2_split_lookup_by_e1(self);
        if (st && st->fast_df2 && musa_df2_dual_env_on() && st->fast_df2_1) {
            if (from >= 1 && to == 0) {
                // from_slot: remember the prefix source; the following prompt
                // read fills only the suffix, so same-slot reuse keeps its KV.
                st->df2_stage_from = from;
                st->df2_stage_lo = -1;
                st->df2_stage_hi = -1;
                st->df2_stage_error = false;
                st->seq0_solo_active = false;
                st->seq0_last_pos = -1;
                // h_df2_ring_ is shared without owner tags: conservative clear on slot->0 resume.
                st->df2_ring_seq0_valid_hi = 0;
            } else if (from == 0 && to >= 1) {
                const int target_slot = musa_df2_slot_for_seq(st, to, true);
                if (target_slot < 0) {
                    st->df2_stage_error = true;
                    st->df2_stage_from = -1;
                    st->df2_stage_lo = -1;
                    st->df2_stage_hi = -1;
                } else {
                    gm::MusaFastDflash2* route = (target_slot == 1) ? st->fast_df2_1.get() : st->fast_df2.get();
                    const bool same_slot_continue = (st->df2_stage_from == to);
                    const int64_t end = self->pos_;
                    const int64_t stage_lo = st->df2_stage_lo;
                    const bool have_stage = (stage_lo >= 0 && end > stage_lo);
                    int prev_dev = 0;
                    (void)cudaGetDevice(&prev_dev);
                    (void)cudaSetDevice(1);
                    bool ok = !st->df2_stage_error && route != nullptr;
                    if (ok && !same_slot_continue) {
                        route->reset();
                        if (have_stage && stage_lo > 0) {
                            const auto& cfg = route->config();
                            const int64_t keep_win = cfg.use_sliding_window
                                                         ? int64_t(cfg.sliding_window)
                                                         : int64_t(Qwen4::kDf2Ring);
                            const int64_t replay_start = std::max<int64_t>(0, end - keep_win);
                            if (st->df2_ring_seq0_valid_hi >= end && (end - replay_start) <= Qwen4::kDf2Ring &&
                                musa_df2_replay_ring_range(self, route, replay_start, end)) {
                                ok = true;
                            } else {
                                ok = false;
                            }
                        } else if (have_stage && !musa_df2_replay_ring_range(self, route, stage_lo, end)) {
                            ok = false;
                        }
                        if (ok) st->df2_owner_poison[target_slot] = false;
                    } else if (ok && same_slot_continue) {
                        if (have_stage &&
                            !musa_df2_replay_ring_range(self, route, stage_lo, end)) {
                            ok = false;
                        }
                    }
                    st->seq0_solo_active = false;
                    st->seq0_last_pos = -1;
                    if (ok) {
                        self->df2_pending_n_ = 0;
                        self->df2_ring_dirty_ = false;
                        st->df2_stage_error = false;
                    } else if (!st->df2_owner_poison[target_slot]) {
                        st->df2_owner_poison[target_slot] = true;
                    }
                    st->df2_stage_from = -1;
                    st->df2_stage_lo = -1;
                    st->df2_stage_hi = -1;
                    (void)cudaSetDevice(prev_dev);
                }
            }
        }
    }
    original_q4_on_copy_seq(self, from, to);
}
#endif

// === HERD_MUSA_B2_GPU0_DRAFT (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:19513) ===
// Wave CDM-11: GPU0 independent blk.40-only mini-engine e_dr0 for zero-bubble B=2 Tik-Tok draft overlap.
std::mutex& musa_gpu0_draft_mu() {
    static std::mutex mu;
    return mu;
}

std::unordered_map<const Engine*, std::unique_ptr<Qwen4>>& musa_gpu0_draft_map() {
    static std::unordered_map<const Engine*, std::unique_ptr<Qwen4>> m;
    return m;
}

Qwen4* musa_gpu0_draft_lookup(const Engine* e0) noexcept {
    if (!e0) return nullptr;
    std::lock_guard<std::mutex> lk(musa_gpu0_draft_mu());
    auto& m = musa_gpu0_draft_map();
    auto it = m.find(e0);
    return (it != m.end()) ? it->second.get() : nullptr;
}

void musa_gpu0_draft_destroy(const Engine* e0) noexcept {
    if (!e0) return;
    std::unique_ptr<Qwen4> dr0;
    {
        std::lock_guard<std::mutex> lk(musa_gpu0_draft_mu());
        auto& m = musa_gpu0_draft_map();
        auto it = m.find(e0);
        if (it == m.end()) return;
        dr0 = std::move(it->second);
        m.erase(it);
    }
    if (dr0) {
        int prev_dev = 0;
        (void)cudaGetDevice(&prev_dev);
        (void)cudaSetDevice(0);
        if (dr0->st_) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(dr0->st_));
        dr0.reset();
        (void)cudaSetDevice(prev_dev);
    }
}

bool musa_gpu0_draft_init(Engine* e0, const Options& o) noexcept {
    if (!e0 || !e0->next_ || !e0->next_->draft_ || gm::sym_tp2_enabled_by_env() ||
        !gm::sym_pp_gpu0_draft_enabled_by_env()) {
        return false;
    }
    auto* q4_0 = dynamic_cast<Qwen4*>(e0);
    auto* q4_1 = dynamic_cast<Qwen4*>(e0->next_.get());
    if (!q4_0 || !q4_1 || e0->device_ != 0 || q4_1->device_ != 1 ||
        e0->opt_.basinkv || q4_0->kv_ring() != 0 || q4_1->kv_ring() != 0 || q4_1->kv_rs_ != 0) {
        return false;
    }
    if (!gm::sym_pp_init_runtime(/*with_ep2=*/false) || !gm::sym_pp_is_ready()) {
        return false;
    }

    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    struct RestoreDev {
        int dev;
        ~RestoreDev() { (void)cudaSetDevice(dev); }
    } rd{prev_dev};

    if (cudaSetDevice(0) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }

    try {
        auto dr0 = std::make_unique<Qwen4>();
        Options do_opt = o;
        do_opt.layer_split.clear();
        do_opt.draft = true;
        do_opt.vram_pool = false;
        do_opt.window = e0->opt_.window;
        dr0->workers_ = e0->workers_;
        dr0->lo_ = q4_1->n_layer_;
        dr0->end_ = -1;
        dr0->split_ = false;
        dr0->load(do_opt);

        // Upstream Engine::alloc() allocates d_ids_/d_wts_/d_slots_ inside `if (mmq_)`, where
        // the MMQ tile scan only covers [0, n_layer_). For blk.40-only dr0 (lo_ == hi_ == n_layer_),
        // mmq_ is null, so allocate the ~85 KiB IMMA MoE routing scratch via dr0->dmalloc() (tracked
        // & freed automatically by Engine::~Engine() on device 0 with zero leaks).
        if (!dr0->d_ids_ || !dr0->d_wts_ || !dr0->d_slots_) {
            const size_t rr = size_t(std::max(1, dr0->card_rows()));
            if (!dr0->d_ids_) {
                dr0->d_ids_ = static_cast<int32_t*>(dr0->dmalloc(rr * sizeof(int32_t), "gpu0 draft d_ids"));
            }
            if (!dr0->d_wts_) {
                dr0->d_wts_ = static_cast<float*>(dr0->dmalloc(rr * sizeof(float), "gpu0 draft d_wts"));
            }
            if (!dr0->d_slots_) {
                const size_t nslots = size_t(std::max(1, dr0->n_layer_)) * size_t(std::max(1, dr0->n_expert_));
                dr0->d_slots_ = static_cast<void**>(dr0->dmalloc(nslots * sizeof(void*), "gpu0 draft d_slots"));
                (void)cudaMemset(dr0->d_slots_, 0, nslots * sizeof(void*));
            }
        }

        const int il = dr0->n_layer_;
        const bool p_draft = dr0->draft_;
        const bool p_cached = dr0->all_cached();
        const bool p_dev = (dr0->device_ == 0);
        const bool p_il = (il == q4_1->n_layer_);
        const bool p_bounds = (il >= 0 && il < int(dr0->layers_.size()) && il < int(dr0->blocks_.size()));
        const bool p_moe = p_bounds && dr0->layers_[size_t(il)].moe;
        const bool p_hn = (dr0->hn_ != nullptr);
        const bool p_dpicks = (dr0->d_picks_ != nullptr);
        const bool p_hpicks = (dr0->h_picks_ != nullptr);
        const bool p_dids = (dr0->d_ids_ != nullptr);
        const bool p_dwts = (dr0->d_wts_ != nullptr);
        const bool p_dslots = (dr0->d_slots_ != nullptr);
        const bool p_hc = (dr0->hc_dim_ == q4_1->hc_dim_);
        const bool p_seq = (dr0->sequences() == q4_1->sequences());
        const bool p_kvrs = (dr0->kv_rs_ == 0);
        const auto* u4_exp = p_bounds ? gm::imma_lookup_u4_experts(dr0.get(), il) : nullptr;
        const bool p_u4_exp = (u4_exp != nullptr);
        const bool p_slots = p_bounds && (musa_layer_slots(dr0.get(), il) != nullptr);
        const bool p_u4_out = (gm::imma_lookup_u4_dense(dr0->output_.p) != nullptr);
        const bool ok =
            p_draft && p_cached && p_dev && p_il && p_bounds && p_moe &&
            p_hn && p_dpicks && p_hpicks && p_dids && p_dwts && p_dslots &&
            p_hc && p_seq && p_kvrs && p_u4_exp && p_slots && p_u4_out;
        if (!ok) {
            const int exp_total = std::max(0, dr0->n_moe_) * std::max(0, dr0->n_expert_);
            const int exp_is_u3 = u4_exp ? (u4_exp->is_u3 ? 1 : 0) : -1;
            std::fprintf(
                stderr,
                "[herd-sym-pp] GPU0 blk.40 mini-engine validation failed "
                "(draft=%d all_cached=%d cached=%d/%d dev=%d il_eq=%d bounds=%d moe=%d "
                "hn=%d d_picks=%d h_picks=%d d_ids=%d d_wts=%d d_slots=%d "
                "hc_eq=%d seq_eq=%d kv_rs0=%d u4_exp=%d u4_exp_is_u3=%d layer_slots=%d u4_out=%d); "
                "falling back to GPU1 draft\n",
                int(p_draft), int(p_cached), dr0->cached_, exp_total, int(p_dev), int(p_il),
                int(p_bounds), int(p_moe), int(p_hn), int(p_dpicks), int(p_hpicks),
                int(p_dids), int(p_dwts), int(p_dslots), int(p_hc), int(p_seq),
                int(p_kvrs), int(p_u4_exp), exp_is_u3, int(p_slots), int(p_u4_out));
            dr0.reset();
            return false;
        }
        size_t free_b = 0, total_b = 0;
        (void)cudaMemGetInfo(&free_b, &total_b);
        std::fprintf(stderr,
                     "[herd-sym-pp] GPU0 blk.40 mini-engine ACTIVE (lo=%d, cached=%d, seqs=%d, gpu0_free=%.0f MiB)\n",
                     dr0->lo_, dr0->cached_, dr0->sequences(), double(free_b) / double(1ull << 20));
        std::lock_guard<std::mutex> lk(musa_gpu0_draft_mu());
        musa_gpu0_draft_map()[e0] = std::move(dr0);
        return true;
    } catch (const std::exception& err) {
        std::fprintf(stderr, "[herd-sym-pp] GPU0 blk.40 mini-engine init error (%s); falling back to GPU1 draft\n",
                     err.what());
        return false;
    } catch (...) {
        std::fprintf(stderr, "[herd-sym-pp] GPU0 blk.40 mini-engine unknown init error; falling back to GPU1 draft\n");
        return false;
    }
}

bool sync_blk40_kv_and_hn(Qwen4* src, Qwen4* dst, int seq, int64_t pos_from, int64_t pos_to) noexcept {
    if (!src || !dst || src->n_layer_ != dst->n_layer_ || src->hc_dim_ != dst->hc_dim_ ||
        src->kv_rs_ != 0 || dst->kv_rs_ != 0 ||
        seq < 0 || seq >= src->sequences() || seq >= dst->sequences()) {
        return false;
    }
    const int il = src->n_layer_;
    if (il < 0 || il >= int(src->blocks_.size()) || il >= int(dst->blocks_.size())) return false;

    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    struct RestoreDev {
        int dev;
        ~RestoreDev() { (void)cudaSetDevice(dev); }
    } rd{prev_dev};

    try {
        // 1. Drain src compute stream so all writes in VRAM are globally visible.
        if (cudaSetDevice(src->device_) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        src->hold(seq);
        if (src->st_ && cudaStreamSynchronize(static_cast<cudaStream_t>(src->st_)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }

        // 2. Bind dst sequence and grow KV backing store to cover target positions (including ahead_pos_ row).
        if (cudaSetDevice(dst->device_) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        dst->hold(seq);
        dst->end_read();
        const int64_t eff_pos_to =
            (src->ahead_pos_ >= 0) ? std::max<int64_t>(pos_to, src->ahead_pos_ + 1) : pos_to;
        const int64_t need_rows = std::max<int64_t>(eff_pos_to, src->pos_) + 3;
        if (need_rows > dst->opt_.max_context) return false;
        dst->cover(need_rows);

        // 3. Synchronize scalar sequence metadata (pos, ahead_pos/tok, images -> exact turn(row)).
        const int64_t cap_rows = std::min(src->kv_rows_, dst->kv_rows_);
        const int64_t r_from = std::max<int64_t>(0, pos_from);
        const int64_t r_to = std::min<int64_t>(std::max<int64_t>(0, eff_pos_to), cap_rows);
        dst->pos_ = src->pos_;
        if (src->ahead_pos_ >= 0 && r_to > src->ahead_pos_) {
            dst->ahead_pos_ = src->ahead_pos_;
            dst->ahead_tok_ = src->ahead_tok_;
        } else {
            dst->ahead_pos_ = -1;
            dst->ahead_tok_ = -1;
        }
        dst->images_ = src->images_;
        ++dst->images_set_;

        cudaStream_t src_st = static_cast<cudaStream_t>(src->st_);
        cudaStream_t dst_st = static_cast<cudaStream_t>(dst->st_);
        std::vector<uint8_t> stage;

        // Helper: VMM-safe two-hop transfer (src-local D2H -> dst-local H2D) for VMM-backed KV planes.
        // Engine::kv_alloc() uses cuMemSetAccess(count=1) granting single-device access only,
        // so cross-GPU D2D on VMM KV planes is invalid on MUSA/CUDA. sync_blk40_kv_and_hn
        // runs only once at burst entry/exit (<0.5 MiB delta -> <0.05 ms/64 beats).
        auto copy_cross_gpu = [&](const void* src_ptr, void* dst_ptr, size_t bytes, const char* tag) -> bool {
            if (bytes == 0) return true;
            stage.resize(bytes);
            if (cudaSetDevice(src->device_) != cudaSuccess) {
                std::fprintf(stderr, "[herd-sym-pp] sync_blk40(%s): set src dev=%d failed\n", tag, src->device_);
                (void)cudaGetLastError();
                return false;
            }
            cudaError_t e1 = cudaMemcpyAsync(stage.data(), src_ptr, bytes, cudaMemcpyDeviceToHost, src_st);
            if (e1 == cudaSuccess) e1 = cudaStreamSynchronize(src_st);
            if (e1 != cudaSuccess) {
                std::fprintf(stderr, "[herd-sym-pp] sync_blk40(%s): D2H dev=%d bytes=%zu failed: %s\n",
                             tag, src->device_, bytes, cudaGetErrorString(e1));
                (void)cudaGetLastError();
                return false;
            }
            if (cudaSetDevice(dst->device_) != cudaSuccess) {
                std::fprintf(stderr, "[herd-sym-pp] sync_blk40(%s): set dst dev=%d failed\n", tag, dst->device_);
                (void)cudaGetLastError();
                return false;
            }
            cudaError_t e2 = cudaMemcpyAsync(dst_ptr, stage.data(), bytes, cudaMemcpyHostToDevice, dst_st);
            if (e2 == cudaSuccess) e2 = cudaStreamSynchronize(dst_st);
            if (e2 != cudaSuccess) {
                std::fprintf(stderr, "[herd-sym-pp] sync_blk40(%s): H2D dev=%d bytes=%zu failed: %s\n",
                             tag, dst->device_, bytes, cudaGetErrorString(e2));
                (void)cudaGetLastError();
                return false;
            }
            return true;
        };

        // 4. Copy hn_[0] (plain dmalloc non-VMM row 0 = last trunk residual, hc_dim_ floats = 32 KiB) via UVA D2D.
        const size_t hn_bytes = size_t(src->hc_dim_) * sizeof(float);
        if (src->hn_ && dst->hn_ && hn_bytes > 0) {
            cudaError_t eh = cudaMemcpyAsync(dst->hn_, src->hn_, hn_bytes, cudaMemcpyDeviceToDevice, dst_st);
            if (eh == cudaSuccess) eh = cudaStreamSynchronize(dst_st);
            if (eh != cudaSuccess) {
                std::fprintf(stderr, "[herd-sym-pp] sync_blk40(hn0): UVA D2D failed: %s\n", cudaGetErrorString(eh));
                (void)cudaGetLastError();
                return false;
            }
        }

        // 5. Copy every active blk.40 KV & indexer plane using Engine::bufs_ exact (bytes, per) metadata.
        auto find_buf = [](const Engine* eng, const void* ptr, size_t& out_bytes, int& out_per) -> bool {
            if (!eng || !ptr) return false;
            for (const auto& b : eng->bufs_) {
                if (b.p == ptr) {
                    out_bytes = b.bytes;
                    out_per = b.per;
                    return true;
                }
            }
            return false;
        };

        const auto& bs = src->blocks_[size_t(il)];
        const auto& bd = dst->blocks_[size_t(il)];
        const std::pair<const void*, void*> planes[] = {
            {bs.k_codes, bd.k_codes},
            {bs.k_scales, bd.k_scales},
            {bs.v_codes, bd.v_codes},
            {bs.v_scales, bd.v_scales},
            {bs.keys, bd.keys},
            {bs.vals, bd.vals},
            {bs.k_q4, bd.k_q4},
            {bs.v_q4, bd.v_q4},
            {bs.idx_pool, bd.idx_pool},
            {bs.idx_raw_ring, bd.idx_raw_ring},
        };

        int plane_idx = 0;
        for (const auto& [sp, dp] : planes) {
            const int pid = plane_idx++;
            if (!sp && !dp) continue;
            if (!sp || !dp) {
                std::fprintf(stderr, "[herd-sym-pp] sync_blk40: plane[%d] null mismatch sp=%p dp=%p\n", pid, sp, dp);
                return false;
            }
            size_t s_bytes = 0, d_bytes = 0;
            int s_per = 0, d_per = 0;
            if (!find_buf(src, sp, s_bytes, s_per) || !find_buf(dst, dp, d_bytes, d_per) ||
                s_bytes != d_bytes || s_per != d_per) {
                std::fprintf(stderr,
                             "[herd-sym-pp] sync_blk40: plane[%d] buf meta mismatch s=(%zu,%d) d=(%zu,%d)\n",
                             pid, s_bytes, s_per, d_bytes, d_per);
                return false;
            }
            size_t byte_off = 0;
            size_t byte_len = 0;
            if (s_per == 0) {
                // seq_alloc() fixed buffer (e.g. idx_raw_ring): always copy complete buffer.
                byte_off = 0;
                byte_len = s_bytes;
            } else if (s_per == 1) {
                // Per-row KV plane (saw4k4v codes/scales, q8_0, bf16, q4_0): exact [r_from, r_to).
                if (r_to > r_from) {
                    byte_off = size_t(r_from) * s_bytes;
                    byte_len = size_t(r_to - r_from) * s_bytes;
                }
            } else {
                // Strided block plane (idx_pool, per = idx_block): cover all blocks touching [r_from, r_to).
                const int64_t max_blk = (cap_rows + s_per - 1) / s_per;
                const int64_t b_from = r_from / s_per;
                const int64_t b_to = std::min<int64_t>((r_to + s_per - 1) / s_per, max_blk);
                if (b_to > b_from) {
                    byte_off = size_t(b_from) * s_bytes;
                    byte_len = size_t(b_to - b_from) * s_bytes;
                }
            }
            if (byte_len > 0) {
                const auto* src_ptr = static_cast<const uint8_t*>(sp) + byte_off;
                auto* dst_ptr = static_cast<uint8_t*>(dp) + byte_off;
                if (!copy_cross_gpu(src_ptr, dst_ptr, byte_len, "kv_plane")) {
                    return false;
                }
            }
        }
        return true;
    } catch (const std::exception& err) {
        std::fprintf(stderr, "[herd-sym-pp] sync_blk40 exception: %s\n", err.what());
        (void)cudaGetLastError();
        return false;
    } catch (...) {
        std::fprintf(stderr, "[herd-sym-pp] sync_blk40 unknown exception\n");
        (void)cudaGetLastError();
        return false;
    }
}

// === HERD_MUSA_DFLASH2_DIR / HERD_MUSA_B2_GPU0_DRAFT (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:19867) ===
    if (eng) {
        if (!musa_dflash2_split_init(eng.get(), o)) {
            musa_dflash2_single_gpu_setup_attn_tap(eng.get());
        }
    }
    if (eng && eng->next_ && eng->next_->draft_ &&
        !gm::sym_tp2_enabled_by_env() && gm::sym_pp_gpu0_draft_enabled_by_env()) {
        (void)musa_gpu0_draft_init(eng.get(), o);
    }

// === HERD_MUSA_SYM_EP2 (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:19947) ===
        imma_repack_active() && !gm::sym_tp2_enabled_by_env() && !gm::sym_ep2_enabled_by_env()) {

// === HERD_MUSA_B2_GPU0_DRAFT (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:19978) ===
static inline Qwen4* musa_gpu0_draft_lookup(const Engine*) noexcept { return nullptr; }
static inline bool sync_blk40_kv_and_hn(Qwen4*, Qwen4*, int, int64_t, int64_t) noexcept { return false; }

// === HERD_MUSA_DFLASH2_DIR (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:20914) ===
        {"_ZN6strata4poly5Qwen412on_read_doneEli", "grouped-moe.musa-q4-on-read-done", herd::raw(&musa_q4_on_read_done), reinterpret_cast<void**>(&original_q4_on_read_done), Pad::compiler},
        {"_ZN6strata4poly5Qwen412on_eval_doneEli", "grouped-moe.musa-q4-on-eval-done", herd::raw(&musa_q4_on_eval_done), reinterpret_cast<void**>(&original_q4_on_eval_done), Pad::compiler},
        {"_ZN6strata4poly5Qwen410begin_stepEPKii", "grouped-moe.musa-q4-begin-step", herd::raw(&musa_q4_begin_step), reinterpret_cast<void**>(&original_q4_begin_step), Pad::compiler},
        {"_ZN6strata4poly5Qwen411guess_blockEi", "grouped-moe.musa-q4-guess-block", herd::raw(&musa_q4_guess_block), reinterpret_cast<void**>(&original_q4_guess_block), Pad::compiler},
        {"_ZN6strata4poly5Qwen48on_resetEv", "grouped-moe.musa-q4-on-reset", herd::raw(&musa_q4_on_reset), reinterpret_cast<void**>(&original_q4_on_reset), Pad::compiler},
        {"_ZN6strata4poly5Qwen410layer_tailERNS0_5LayerEii", "grouped-moe.musa-q4-layer-tail", herd::raw(&musa_q4_layer_tail), reinterpret_cast<void**>(&original_q4_layer_tail), Pad::compiler},
        {"_ZN6strata4poly5Qwen411on_copy_seqEii", "grouped-moe.musa-q4-on-copy-seq", herd::raw(&musa_q4_on_copy_seq), reinterpret_cast<void**>(&original_q4_on_copy_seq), Pad::compiler},

// === HERD_MUSA_SYM_EP2 (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:21553) ===
    if (!packed_on || !musa_batch_mtp_enabled() || N < 4 || N > 16 || n_groups < 2 || n_groups > 4 ||
        sym_ep2_is_ready() || burst <= 0 || !sym_pp_can_take_pair(&e0, max_rows)) {

// === HERD_MUSA_SYM_EP2 (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:23200) ===
    if (!bgen_mtp_tiktok_on || !musa_batch_mtp_enabled() || N < 2 ||
        sym_ep2_is_ready() || burst <= 0 || !sym_pp_can_take_pair(&e0, 2)) {

// === HERD_MUSA_DF2_DUAL / HERD_MUSA_DF2_HOTTAIL_PREPARE / HERD_MUSA_DF2_DUAL_NDRAFT / HERD_MUSA_DF2_DUAL_TRACE (STRIP_LOSER_OFF / CASCADE_STRIP_OFF, features/grouped-moe/src/seams.cpp:27628) ===
#if defined(__MUSA_BUILD__)
// Wave DF2-DUAL C1/C3: fail-closed opt-in HERD_MUSA_DF2_DUAL for the DF2
// dual-stream TikTok loop (default OFF; invalid values abort). The entry
// requires both per-slot FastDF2 instances and dispatches the fallback-safe
// dual-slot beat loop; gate failures decline to the legacy generic paths.
static bool musa_df2_dual_tiktok_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DF2_DUAL");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] FATAL: invalid HERD_MUSA_DF2_DUAL='%s' "
                     "(expected unset, '', '0', or '1'); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// Wave X47 DF2 hot-tail prepare discriminator: fail-closed opt-in default OFF.
// When enabled, the dual-slot beat loop runs the same per-seq cold->hot restore
// that musa_sym_pp_bgen_mtp_tiktok performs at entry (seams.cpp MTP prepare).
static bool musa_df2_hot_tail_prepare_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DF2_HOTTAIL_PREPARE");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] FATAL: invalid HERD_MUSA_DF2_HOTTAIL_PREPARE='%s' "
                     "(expected unset, '', '0', or '1'); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// Wave X48 DF2 dual multi-step draft count: fail-closed opt-in (default 1, valid 1..7).
static int musa_df2_dual_ndraft() noexcept {
    static const int nd = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_DF2_DUAL_NDRAFT");
        if (!v || !*v) return 1;
        if (v[0] >= '1' && v[0] <= '7' && v[1] == '\0') return int(v[0] - '0');
        std::fprintf(stderr,
                     "[herd-musa] FATAL: invalid HERD_MUSA_DF2_DUAL_NDRAFT='%s' "
                     "(expected unset, '', or '1'..'7'); refusing to guess\n",
                     v);
        std::abort();
    }();
    return nd;
}

bool musa_sym_pp_bgen_df2_tiktok(strata::poly::Engine& e0, void* session,
                                 SymSlotLayout* slots, const std::vector<int>& active_b,
                                 bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    if (!musa_df2_dual_tiktok_enabled()) return false;
    // C3 gate: both per-slot FastDF2 instances must be wired before this entry
    // is considered; a null slot means split_init never cloned slot 1.
    MusaDflash2SplitState* df2_st = musa_dflash2_split_lookup(&e0);
    if (!df2_st || !df2_st->fast_df2 || !df2_st->fast_df2_1) return false;
    // wlen=2 preconditions (same gate shape as musa_sym_pp_bgen_mtp_tiktok, DF2 flavor):
    // dual-card split pair, e1 in DF2 block-guess shape instead of draft_ shape.
    strata::poly::Engine* e1 = e0.next_.get();
    if (!e1 || e0.draft_ || e0.block_guess_ || !e1->block_guess_ || !e1->hn_ ||
        active_b.size() < 2 || e0.opt_.window < 2 || e1->opt_.window < 2) {
        return false;
    }
    // Wave DF2-DUAL C3: dual-slot beat loop (wlen=2, ndraft=1) with one-beat
    // asynchronous draft overlap.
    // Reuses the MTP verified-window path (sym_pp_window_stage0/1 + keep semantics):
    // per active slot: stage0+stage1 verify of toks{next, guess} (guess primed -1),
    // commit kept in {1,2} on both cards, then clear pending BEFORE draft_launch
    // (R3) and launch DF2 drafts on BOTH instances (R2). Each slot's taps are
    // copied into its per-slot backup on st1 BEFORE its draft_launch reads them;
    // the guess is consumed before that slot's next stage0. Per-slot backups keep
    // the shared landing buffer safe to overwrite while a draft is inflight.
    auto* q4_1 = dynamic_cast<Qwen4*>(e1);
    const bool whole_ok = e1->opt_.graphs && musa_b2_top2_diag_graph_ok() && !e1->recording_;
    (void)whole_ok;
    if (!q4_1 || !q4_1->df2_ || !q4_1->d_df2_backup_ || !df2_st->df2_backup_slots[0] ||
        !df2_st->df2_backup_slots[1] || !e1->d_picks_ || !e1->h_picks_ ||
        e1->wlogits_rows_ < 3 || e0.wlogits_rows_ < 2 ||
        e0.card_rows() < 2 * e0.n_used_ || e1->card_rows() < 2 * e1->n_used_ ||
        (e0.rec_n_ > 0 && !e0.step_snap_) || (e1->rec_n_ > 0 && !e1->step_snap_)) {
        return false;
    }
    if (!musa_batch_mtp_enabled()) return false;
    {
        std::lock_guard<std::mutex> lk(sym_batch_mtp_mu());
        if (sym_batch_mtp_map().count(&e0) != 0) return false;
    }
    const int N = int(active_b.size());
    if (N != 2) return false;
    const int home0 = e0.bound_;
    const int home1 = e1->bound_;
    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    struct TikRestore {
        Engine* a; Engine* b; int ha, hb, pd;
        ~TikRestore() {
            try { if (b->bound_ != hb) { (void)cudaSetDevice(1); b->hold(hb); } } catch (...) {}
            try { if (a->bound_ != ha) { (void)cudaSetDevice(0); a->hold(ha); } } catch (...) {}
            (void)cudaSetDevice(pd);
        }
    } tik_restore{&e0, e1, home0, home1, prev_dev};
    auto abort_beat = [&](const char* what) noexcept -> bool {
        std::fprintf(stderr, "[herd-df2] %s; aborting fail-closed\n", what);
        std::abort();
    };
    struct Df2TikSlot {
        int b = 0;
        int seq = 0;
        int df2_slot = -1;
        int32_t toks[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int wlen = 1;
        float* snap0 = nullptr;
        float* snap1 = nullptr;
        int snap_key = 0;
        int64_t pending_pos0 = 0;
        int pending_n = 0;
        bool inflight = false;
        int inflight_ndraft = 0;
        uint64_t total_drafted = 0;
        uint64_t total_accepted = 0;
    };
    const int req_ndraft = musa_df2_dual_ndraft();
    auto df2_window_cap_ok = [&](int w) noexcept -> bool {
        if (w <= 2) return true;
        const int need_snaps = w - 1;
        return (e0.opt_.window >= w) && (e1->opt_.window >= w) &&
               (e0.rec_n_ == 0 || (e0.snap_ && e0.snap_places_ >= need_snaps &&
                                   e0.step_snap_ && (e0.opt_.batch + 1) >= need_snaps)) &&
               (e1->rec_n_ == 0 || (e1->snap_ && e1->snap_places_ >= need_snaps &&
                                    e1->step_snap_ && (e1->opt_.batch + 1) >= need_snaps)) &&
               (e0.wlogits_rows_ >= w) && (e1->wlogits_rows_ >= std::max(3, w)) &&
               (e0.card_rows() >= w * e0.n_used_) && (e1->card_rows() >= w * e1->n_used_) &&
               sym_pp_can_take_pair(&e0, w);
    };
    int eff_ndraft = 1;
    for (int nd = req_ndraft; nd >= 2; --nd) {
        if (df2_window_cap_ok(nd + 1)) {
            eff_ndraft = nd;
            break;
        }
    }
    const bool use_multi_snap = (eff_ndraft >= 2);
    auto df2_finish_guess = [&](Df2TikSlot& slot, bool keep_guess) {
        if (!slot.inflight) return;
        const int nd = (slot.inflight_ndraft > 0) ? slot.inflight_ndraft : 1;
        int32_t draft_toks[gm::MusaFastDflash2::kMaxDrafts] = {};
        float draft_probs[gm::MusaFastDflash2::kMaxDrafts] = {};
        std::string err;
        if (slot.df2_slot == 0) {
            if (!df2_st->fast_df2->draft_finish(nd, draft_toks, draft_probs, err)) {
                abort_beat("DF2 slot0 draft_finish failed");
            }
        } else {
            if (!df2_st->fast_df2_1->draft_finish(nd, draft_toks, draft_probs, err)) {
                abort_beat("DF2 slot1 draft_finish failed");
            }
        }
        slot.inflight = false;
        slot.inflight_ndraft = 0;
        if (!keep_guess) {
            slot.toks[1] = -1;
            slot.wlen = 1;
            return;
        }
        int got = 0;
        for (int k = 0; k < nd && k < 7; ++k) {
            if (draft_toks[k] < 0) break;
            slot.toks[1 + got] = draft_toks[k];
            ++got;
        }
        slot.wlen = 1 + got;
    };
    std::vector<Df2TikSlot> S;
    S.reserve(size_t(N));
    for (int s_i = 0; s_i < N; ++s_i) {
        const int b = active_b[size_t(s_i)];
        const int s = b + 1;
        if (s < 0 || s >= e0.sequences() || s >= e1->sequences()) return false;
        const int64_t p0 = (s == e0.bound_) ? e0.pos_ : e0.seqs_[size_t(s)].pos;
        const int64_t p1 = (s == e1->bound_) ? e1->pos_ : e1->seqs_[size_t(s)].pos;
        if (p0 != p1 || p0 + 2 > e0.opt_.max_context || p1 + 2 > e1->opt_.max_context) return false;
        Df2TikSlot st_slot;
        st_slot.b = b;
        st_slot.seq = s;
        st_slot.toks[0] = slots[b].next;
        st_slot.toks[1] = -1;
        st_slot.wlen = 1;
        if (use_multi_snap) {
            st_slot.snap0 = (e0.rec_n_ > 0) ? ((s_i == 0) ? e0.snap_ : e0.step_snap_) : nullptr;
            st_slot.snap1 = (e1->rec_n_ > 0) ? ((s_i == 0) ? e1->snap_ : e1->step_snap_) : nullptr;
            st_slot.snap_key = 0x200 + s_i;
        } else {
            st_slot.snap0 = (e0.rec_n_ > 0) ? (e0.step_snap_ + size_t(s) * size_t(e0.rec_n_)) : nullptr;
            st_slot.snap1 = (e1->rec_n_ > 0) ? (e1->step_snap_ + size_t(s) * size_t(e1->rec_n_)) : nullptr;
            st_slot.snap_key = 0x100 + s;
        }
        S.push_back(st_slot);
    }
    for (Df2TikSlot& st_slot : S) {
        st_slot.df2_slot = musa_df2_slot_for_seq(df2_st, st_slot.seq, true);
        if (st_slot.df2_slot < 0) return false;
        if (df2_st->df2_owner_poison[st_slot.df2_slot]) return false;
    }
    if (S[0].df2_slot == S[1].df2_slot) return false;
    if (musa_df2_hot_tail_prepare_enabled() && herd_q4_hot_tail_prepare_single) {
        int prep_prev_dev = 0;
        (void)cudaGetDevice(&prep_prev_dev);
        for (const Df2TikSlot& st_slot : S) {
            const int64_t p0 = (st_slot.seq == e0.bound_) ? e0.pos_ : e0.seqs_[size_t(st_slot.seq)].pos;
            const int64_t p1 = (st_slot.seq == e1->bound_) ? e1->pos_ : e1->seqs_[size_t(st_slot.seq)].pos;
            (void)cudaSetDevice(0);
            herd_q4_hot_tail_prepare_single(&e0, st_slot.seq, p0);
            (void)cudaSetDevice(1);
            herd_q4_hot_tail_prepare_single(e1, st_slot.seq, p1);
        }
        (void)cudaSetDevice(prep_prev_dev);
    }
    const size_t tap_floats_total = size_t(q4_1->df2_->n_taps()) * size_t(q4_1->n_embd_);
    const size_t tap_slice = tap_floats_total * size_t(DFlash2Drafter::kMaxRows);
    const int max_beats = sym_tiktok_burst() * N;
    if (max_beats < 1) return false;
    {
        static std::atomic<int> trace_count{0};
        const int tc = trace_count.fetch_add(1, std::memory_order_relaxed);
        const char* trace_env = std::getenv("HERD_MUSA_DF2_DUAL_TRACE");
        if (tc == 0 || (trace_env && trace_env[0] == '1')) {
            std::fprintf(stderr,
                         "[herd-df2-dual] hit N=2 seq0=%d slot0=%d seq1=%d slot1=%d req_nd=%d eff_nd=%d\n",
                         S[0].seq, S[0].df2_slot, S[1].seq, S[1].df2_slot, req_ndraft, eff_ndraft);
        }
    }
    // Prime Beat 0 (Tik-Tok): GPU0 stage0(S0, slot0, prev=-1) -> GPU1 stage1(S0, slot0)
    // while GPU0 immediately runs stage0(S1, slot1, prev=0) concurrently with stage1(S0).
    {
        cudaSetDevice(0);
        e0.hold(S[0].seq);
        if (!sym_pp_window_stage0(&e0, S[0].toks, S[0].wlen, nullptr, 0, -1,
                                  S[0].snap0, S[0].snap_key)) {
            abort_beat("DF2 prime stage0(S0) failed");
        }
        cudaSetDevice(1);
        e1->hold(S[0].seq);
        if (!sym_pp_window_stage1(e1, S[0].toks, S[0].wlen, /*picks=*/true, 0, 0,
                                  S[0].snap1, S[0].snap_key)) {
            abort_beat("DF2 prime stage1(S0) failed");
        }
        cudaSetDevice(0);
        e0.hold(S[1].seq);
        if (!sym_pp_window_stage0(&e0, S[1].toks, S[1].wlen, nullptr, 1, 0,
                                  S[1].snap0, S[1].snap_key)) {
            abort_beat("DF2 prime stage0(S1) failed");
        }
    }
    int mb_cur = 0;
    int mb_nxt = 1;
    int drain_slot = -1;
    bool stop_pipeline = false;
    bool pending_stage0[2] = {false, true};
    int rounds_done = 0;
    for (int beat = 0; beat < max_beats; ++beat) {
        if (stop_pipeline) break;
        for (int turn = 0; turn < 2; ++turn) {
            Df2TikSlot& cur = S[size_t(turn)];
            Df2TikSlot& nxt = S[size_t(turn ^ 1)];
            SymSlotLayout& sl = slots[cur.b];
            // Complete stage1(cur) enqueued by prime / previous turn.
            {
                cudaSetDevice(1);
                if (cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_)) != cudaSuccess) {
                    (void)cudaGetLastError();
                    abort_beat("DF2 beat stage1 sync failed");
                }
            }
            const int wlen_before = cur.wlen;
            const int offered = (wlen_before > 1) ? (wlen_before - 1) : 0;
            cur.total_drafted += static_cast<uint64_t>(offered);
            sl.held.push_back(cur.toks[0]);
            int kept = 1;
            int32_t t = e1->h_picks_[0].token;
            bool alive = true;
            auto emit_one = [&](int32_t tok) -> bool {
                ++sl.produced;
                std::printf("BT %d %d\n", cur.b, int(tok));
                const char* fin = is_eos_fn(session, tok) ? "stop"
                                  : sl.stop ? "cancel"
                                  : sl.produced >= sl.max_new ? "length"
                                  : (static_cast<long long>(sl.held.size()) + 2 > e0.max_context()) ? "length"
                                  : nullptr;
                if (fin) {
                    std::printf("BDONE %d %lld %s %.1f\n", cur.b, sl.produced, fin,
                                std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - sl.t0).count());
                    sl.active = false;
                    return false;
                }
                return true;
            };
            alive = emit_one(t);
            for (int wi = 1; wi < wlen_before && alive; ++wi) {
                if (t != cur.toks[wi]) break;
                sl.held.push_back(t);
                kept = wi + 1;
                t = e1->h_picks_[wi].token;
                alive = emit_one(t);
            }
            if (kept > 1) cur.total_accepted += static_cast<uint64_t>(kept - 1);
            sl.next = t;
            std::fflush(stdout);
            ++rounds_done;
            float* const backup = df2_st->df2_backup_slots[cur.df2_slot];
            // GPU1: keep1(cur) + per-slot landing backup + clear shared pending.
            cudaSetDevice(1);
            e1->hold(cur.seq);
            if (kept < wlen_before) {
                if (e1->rec_n_ > 0 && cur.snap1) {
                    const float* snap_src = cur.snap1 + size_t(kept - 1) * size_t(e1->rec_n_);
                    if (cudaMemcpyAsync(e1->state_, snap_src, size_t(e1->rec_n_) * sizeof(float),
                                        cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(e1->st_)) != cudaSuccess) {
                        (void)cudaGetLastError();
                        abort_beat("DF2 snap1 restore failed");
                    }
                }
                e1->on_keep_truncate(e1->pos_ + kept, kept, wlen_before);
            }
            e1->on_keep(e1->pos_, kept);
            e1->on_after_keep(e1->pos_ + kept);
            e1->pos_ += kept;
            e1->ahead_pos_ = -1;
            e1->stats_.tokens += kept;
            e1->win_ = 0;
            cur.pending_pos0 = q4_1->df2_pending_pos0_;
            cur.pending_n = q4_1->df2_pending_n_;
            const size_t tap_rows = std::min<size_t>(size_t(cur.pending_n), size_t(kept));
            const size_t tap_bytes = tap_rows * tap_floats_total * sizeof(float);
            if (cur.pending_n > 0 && tap_bytes <= tap_slice * sizeof(float)) {
                if (cudaMemcpyAsync(backup, q4_1->df2_->landing(), tap_bytes,
                                    cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(e1->st_)) != cudaSuccess) {
                    (void)cudaGetLastError();
                    abort_beat("DF2 landing backup failed");
                }
            } else if (cur.pending_n > 0) {
                abort_beat("DF2 landing backup exceeds tap_slice");
            }
            q4_1->df2_pending_n_ = 0;
            // GPU0: keep0(cur).
            cudaSetDevice(0);
            e0.hold(cur.seq);
            if (kept < wlen_before) {
                if (e0.rec_n_ > 0 && cur.snap0) {
                    const float* snap_src = cur.snap0 + size_t(kept - 1) * size_t(e0.rec_n_);
                    if (cudaMemcpyAsync(e0.state_, snap_src, size_t(e0.rec_n_) * sizeof(float),
                                        cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(e0.st_)) != cudaSuccess) {
                        (void)cudaGetLastError();
                        abort_beat("DF2 snap0 restore failed");
                    }
                }
                e0.on_keep_truncate(e0.pos_ + kept, kept, wlen_before);
            }
            e0.on_keep(e0.pos_, kept);
            e0.on_after_keep(e0.pos_ + kept);
            e0.pos_ += kept;
            e0.ahead_pos_ = -1;
            e0.stats_.tokens += kept;
            e0.win_ = 0;
            if (!alive) {
                if (drain_slot >= 0) {
                    stop_pipeline = true;
                    break;
                }
                if (!slots[nxt.b].active || !pending_stage0[turn ^ 1]) {
                    stop_pipeline = true;
                    break;
                }
                cudaSetDevice(1);
                e1->hold(nxt.seq);
                if (!sym_pp_window_stage1(e1, nxt.toks, nxt.wlen, /*picks=*/true, mb_nxt, 0,
                                          nxt.snap1, nxt.snap_key)) {
                    abort_beat("DF2 drain stage1 failed");
                }
                pending_stage0[turn ^ 1] = false;
                drain_slot = (turn == 0) ? 1 : 0;
                continue;
            }
            if (drain_slot >= 0) {
                const int drain_rows = std::min(cur.pending_n, kept);
                if (slots[cur.b].active && drain_rows > 0 && cur.pending_pos0 + kept == e1->pos_) {
                    cudaSetDevice(1);
                    if (e1->st_ && cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_)) != cudaSuccess) {
                        (void)cudaGetLastError();
                        abort_beat("DF2 drain tap flush sync failed");
                    }
                    std::string err;
                    gm::MusaFastDflash2* slot_df2 =
                        (cur.df2_slot == 0) ? df2_st->fast_df2.get() : df2_st->fast_df2_1.get();
                    if (!slot_df2 || !slot_df2->context(backup, drain_rows, cur.pending_pos0,
                                                        slot_df2->stream(), err)) {
                        abort_beat("DF2 drain tap context flush failed");
                    }
                }
                stop_pipeline = true;
                break;
            }
            const bool more_beats = (beat + 1 < max_beats);
            const int use_tap_rows = std::min(cur.pending_n, kept);
            const bool have_cur_taps = (use_tap_rows > 0 && cur.pending_pos0 + kept == e1->pos_);
            const bool can_next = slots[cur.b].active && more_beats;
            bool launched = false;
            if (can_next) {
                int cur_nd = 0;
                for (int nd = eff_ndraft; nd >= 1; --nd) {
                    if (sl.produced + nd < sl.max_new &&
                        static_cast<long long>(sl.held.size()) + nd + 2 <= e0.max_context() &&
                        e0.pos_ + nd + 1 <= e0.opt_.max_context &&
                        e1->pos_ + nd + 1 <= e1->opt_.max_context) {
                        cur_nd = nd;
                        break;
                    }
                }
                cur.toks[0] = sl.next;
                cur.toks[1] = -1;
                cur.wlen = 1;
                cur.inflight_ndraft = 0;
                if (cur_nd >= 1) {
                    const float* taps_ptr = nullptr;
                    int n_new = 0;
                    int64_t pos0 = e1->pos_;
                    if (have_cur_taps) {
                        taps_ptr = backup;
                        n_new = use_tap_rows;
                        pos0 = cur.pending_pos0;
                    }
                    cudaSetDevice(1);
                    e1->hold(cur.seq);
                    std::string err;
                    if (cur.df2_slot == 0) {
                        if (!df2_st->fast_df2->draft_launch(taps_ptr, n_new, pos0, sl.next, cur_nd, e1->st_, err)) {
                            abort_beat("DF2 slot0 draft_launch failed");
                        }
                    } else {
                        if (!df2_st->fast_df2_1->draft_launch(taps_ptr, n_new, pos0, sl.next, cur_nd, e1->st_, err)) {
                            abort_beat("DF2 slot1 draft_launch failed");
                        }
                    }
                    cur.inflight = true;
                    cur.inflight_ndraft = cur_nd;
                    launched = true;
                }
            }
            if (slots[cur.b].active && !launched && have_cur_taps) {
                    cudaSetDevice(1);
                if (e1->st_ && cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_)) != cudaSuccess) {
                    (void)cudaGetLastError();
                    abort_beat("DF2 boundary tap flush sync failed");
                }
                    std::string err;
                gm::MusaFastDflash2* slot_df2 =
                    (cur.df2_slot == 0) ? df2_st->fast_df2.get() : df2_st->fast_df2_1.get();
                if (!slot_df2 || !slot_df2->context(backup, use_tap_rows, cur.pending_pos0,
                                                    slot_df2->stream(), err)) {
                    abort_beat("DF2 boundary tap context flush failed");
                }
            }
            if (slots[nxt.b].active && pending_stage0[turn ^ 1]) {
                cudaSetDevice(1);
                e1->hold(nxt.seq);
                if (!sym_pp_window_stage1(e1, nxt.toks, nxt.wlen, /*picks=*/true, mb_nxt, 0,
                                          nxt.snap1, nxt.snap_key)) {
                    abort_beat("DF2 beat stage1 failed");
                }
                pending_stage0[turn ^ 1] = false;
            }
            if (more_beats) {
                // Only consume the inflight draft when launching the next stage0(cur);
                // final-beat inflight drafts are cleaned up after the loop exits.
                if (cur.inflight) {
                    df2_finish_guess(cur, true);
                }
                cudaSetDevice(0);
                e0.hold(cur.seq);
                if (!sym_pp_window_stage0(&e0, cur.toks, cur.wlen, nullptr, mb_cur, mb_nxt,
                                          cur.snap0, cur.snap_key)) {
                    abort_beat("DF2 beat stage0 failed");
                }
                pending_stage0[turn] = true;
                std::swap(mb_cur, mb_nxt);
            }
        }
    }
    for (Df2TikSlot& slot : S) df2_finish_guess(slot, false);
    {
        const uint64_t d0 = S[0].total_drafted;
        const uint64_t a0 = S[0].total_accepted;
        const uint64_t d1 = S[1].total_drafted;
        const uint64_t a1 = S[1].total_accepted;
        if (d0 + d1 > 0 || std::getenv("HERD_MUSA_DF2_DUAL_TRACE")) {
            std::fprintf(stderr,
                         "[herd-df2-dual] stats: ndraft=%d slot0=%llu/%llu (%.1f%%) slot1=%llu/%llu (%.1f%%)\n",
                         eff_ndraft,
                         (unsigned long long)a0, (unsigned long long)d0,
                         d0 ? 100.0 * double(a0) / double(d0) : 0.0,
                         (unsigned long long)a1, (unsigned long long)d1,
                         d1 ? 100.0 * double(a1) / double(d1) : 0.0);
        }
    }
    (void)rounds_done;
    (void)session;
    return true;
}
#endif

// === HERD_MUSA_DF2_DUAL (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:28204) ===
#if defined(__MUSA_BUILD__)
    if (musa_sym_pp_bgen_df2_tiktok(e0, session, slots, active_b, is_eos_fn)) {
        return true;
    }
#endif

// === HERD_MUSA_SYM_EP2 (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:28246) ===
        // Plan B (sym_ep2 ON) or single active slot or burst == 0:
        // Run single full-batch beat with Whole-Pass Graphs + Direct DMA D2D + 8B GPU picks!
        const int burst = sym_tiktok_burst();
        if (active_b.size() < 2 || sym_ep2_is_ready() || burst <= 0) {
            const int n = int(active_b.size());
            std::vector<int> seqs(static_cast<size_t>(n));
            std::vector<int32_t> feed(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) {
                seqs[size_t(i)] = active_b[size_t(i)] + 1;
                feed[size_t(i)] = slots[active_b[size_t(i)]].next;
            }
            if (n == 1) {
                if (herd_q4_hot_tail_prepare_single) {
                    herd_q4_hot_tail_prepare_single(&e0, seqs[0], -1);
                    herd_q4_hot_tail_prepare_single(e1, seqs[0], -1);
                }
            } else if (herd_q4_hot_tail_prepare_batch) {
                herd_q4_hot_tail_prepare_batch(&e0, seqs.data(), n);
            }
            if (!sym_pp_launch_stage0(&e0, seqs.data(), feed.data(), n, 0, -1, true)) {
                cudaSetDevice(prev_dev);
                return false;
            }
            if (sym_ep2_is_ready()) {
                cudaSetDevice(0);
                (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e0.st_));
                sym_ep2_sync_peer(1);
            }
            if (!sym_pp_launch_stage1(e1, seqs.data(), feed.data(), n, 0, /*picks=*/true, false, true)) {
                cudaSetDevice(prev_dev);
                return false;
            }
            cudaSetDevice(1);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
            if (sym_ep2_is_ready()) sym_ep2_sync_peer(0);

// === HERD_MUSA_DFLASH2_DIR / HERD_MUSA_B2_GPU0_DRAFT (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:28540) ===
    // Step 0 (Wave X14-B): Tear down dual-card DFlash-2 drafter + head buffer BEFORE any stream/P2P cleanup.
    musa_dflash2_split_destroy(e);

    // Step 0 (Wave CDM-11): Tear down GPU0 blk.40 mini-engine e_dr0 BEFORE sym_cleanup_all() & e0/e1 destroy
    // so all GPU0 draft graphs/BOs release cleanly with zero Mystery 2 VRAM leaks.
    musa_gpu0_draft_destroy(e);


// === HERD_MUSA_TP2_DENSE (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:28651) ===
#if defined(__MUSA_BUILD__)
    if (gm::tp2_lookup_dense(wqkv_gate_p) || gm::tp2_lookup_dense(ba_p)) return false;
#endif
// (5 occurrences in GDN extern C bridges)

// === HERD_MUSA_TP2_DENSE (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:29068) ===
    if (gm::tp2_lookup_dense(wo_p)) return nullptr;

// === HERD_MUSA_IMMA_REPACK (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:418) ===
#if defined(__MUSA_BUILD__)
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_IMMA_REPACK");
        return !(v && v[0] == '0');
    }();
    return on;

// === HERD_MUSA_GDN_R34_SNAPS (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:447) ===
// Wave X65 D2: Fail-closed toggle for GDN R=3/4 multi-slot pingpong (skips full D2D reconcile).
inline bool musa_gdn_r34_snaps_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_R34_SNAPS");
        if (!v || v[0] == '\0' || (v[0] == 48 && v[1] == '\0')) return false;
        if (v[0] == 49 && v[1] == '\0') return true;
        std::fprintf(stderr, "[herd-gdn] FATAL: invalid HERD_MUSA_GDN_R34_SNAPS='%s'\n", v);
        std::abort();
    }();
    return on;
}


// === HERD_MUSA_MTP_TOP2_TREE (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:770) ===
// Wave X96 Campaign 3: Default OFF + fail-closed mode switch for 1-step sibling-tree MTP.
// 0 = OFF (default), 1 = Top-2 sibling tree (R=3), 2 = Top-3 sibling tree (R=4).
inline int musa_mtp_top2_tree_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_MTP_TOP2_TREE");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return 0;
        if (v[0] == '1' && v[1] == '\0') return 1;
        if (v[0] == '2' && v[1] == '\0') return 2;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_MTP_TOP2_TREE='%s' (expected 0|1|2)\n", v);
        std::abort();
    }();
    return mode;
}


// === HERD_ROCM_SYM_TP2_BATCH_COMMIT (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:990) ===
// Wave R8-B: Fail-closed toggle for batched dual-GPU parallel blk.40 commit in Sym-TP2 --batch-mtp.
bool sym_tp2_parse_rocm_batch_commit_env_value(const char* v) noexcept {
    if (!v || !*v) return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-sym-tp2] FATAL: invalid HERD_ROCM_SYM_TP2_BATCH_COMMIT='%s' "
                 "(expected unset, \"\", '0', or '1')\n",
                 v);
    std::abort();
}

bool sym_tp2_rocm_batch_commit_enabled() noexcept {
    static const bool enabled =
        sym_tp2_parse_rocm_batch_commit_env_value(std::getenv("HERD_ROCM_SYM_TP2_BATCH_COMMIT"));
    return enabled;
}


// === HERD_ROCM_SYM_TP2_PAR_GRAPH_LAUNCH (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:1008) ===
// Wave R9-A: Fail-closed toggle for dual-GPU parallel hipGraphLaunch in Sym-TP2.
bool sym_tp2_parse_rocm_par_graph_launch_env_value(const char* v) noexcept {
    if (!v || !*v) return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-sym-tp2] FATAL: invalid HERD_ROCM_SYM_TP2_PAR_GRAPH_LAUNCH='%s' "
                 "(expected unset, \"\", '0', or '1')\n",
                 v);
    std::abort();
}

bool sym_tp2_rocm_par_graph_launch_enabled() noexcept {
    static const bool enabled =
        sym_tp2_parse_rocm_par_graph_launch_env_value(std::getenv("HERD_ROCM_SYM_TP2_PAR_GRAPH_LAUNCH"));
    return enabled;
}


// === HERD_ROCM_DEFER_MULSIG (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:1026) ===
// Wave R13-D: Fail-closed toggle for deferring QSA q4_mul_sigmoid_q8_1 into U4 wo decode in HIP Sym-TP2.
bool rocm_parse_defer_mulsig_env_value(const char* v) noexcept {
    if (!v || !*v) return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-rocm] FATAL: invalid HERD_ROCM_DEFER_MULSIG='%s' "
                 "(expected unset, \"\", '0', or '1')\n",
                 v);
    std::abort();
}

bool rocm_defer_mulsig_enabled() noexcept {
    static const bool enabled =
        rocm_parse_defer_mulsig_env_value(std::getenv("HERD_ROCM_DEFER_MULSIG"));
    return enabled;
}


// === HERD_ROCM_MTP_BATCH_COPY (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:1044) ===
// Wave R14-A: Fail-closed toggle for batching B=8 --batch-mtp Phase-B hn_/state_ D2D copies into
// a single sym_tp2_batched_copy_f32_ptrs launch (eliminates 8x ROCclr blit lock contention).
bool rocm_parse_mtp_batch_copy_env_value(const char* v) noexcept {
    if (!v || !*v) return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-rocm] FATAL: invalid HERD_ROCM_MTP_BATCH_COPY='%s' "
                 "(expected unset, \"\", '0', or '1')\n",
                 v);
    std::abort();
}

bool rocm_mtp_batch_copy_enabled() noexcept {
    static const bool enabled =
        rocm_parse_mtp_batch_copy_env_value(std::getenv("HERD_ROCM_MTP_BATCH_COPY"));
    return enabled;
}


// === HERD_ROCM_AR_GR_PREP (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:1063) ===
// Wave R15-A: Fail-closed toggle for fusing Per-Row FP16 AllReduce (Attn & MoE-Combine)
// with GR-Prep (RMSNorm + unsigned-offset grouped S8 quant) on HIP Sym-TP2.
bool rocm_parse_ar_gr_prep_env_value(const char* v) noexcept {
    if (!v || !*v) return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-rocm] FATAL: invalid HERD_ROCM_AR_GR_PREP='%s' "
                 "(expected unset, \"\", '0', or '1')\n",
                 v);
    std::abort();
}

bool rocm_ar_gr_prep_enabled() noexcept {
    static const bool enabled =
        rocm_parse_ar_gr_prep_env_value(std::getenv("HERD_ROCM_AR_GR_PREP"));
    return enabled;
}


// === HERD_ROCM_TP3_GR_U8 (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:1082) ===
bool rocm_opt_in(const char* name, bool default_on = false) noexcept;
bool rocm_tp3_gr_u8_enabled() noexcept {
    static const bool enabled = rocm_opt_in("HERD_ROCM_TP3_GR_U8", true);
    return enabled;
}


// === HERD_ROCM_TP2_FAST_ORCH (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:1088) ===
// Wave R16-A: Fail-closed toggle for fast Sym-TP2 orchestration (Verify graph-absorbed broadcast,
// parallel zero-alloc graph key lookup, dedicated Draft pinned staging, and Draft-in-Flight anchor prestage).
bool rocm_parse_tp2_fast_orch_env_value(const char* v) noexcept {
    if (!v || !*v) return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-rocm] FATAL: invalid HERD_ROCM_TP2_FAST_ORCH='%s' "
                 "(expected unset, \"\", '0', or '1')\n",
                 v);
    std::abort();
}

bool rocm_tp2_fast_orch_enabled() noexcept {
    static const bool enabled =
        rocm_parse_tp2_fast_orch_env_value(std::getenv("HERD_ROCM_TP2_FAST_ORCH"));
    return enabled;
}


// === HERD_ROCM_WO_PERHEAD128 (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:1107) ===
// Wave R18-B2: Fail-closed toggle for HIP PerHead128 U4 wo decode (rows <= 16, eliminating 40x quant launches/step).
bool rocm_parse_wo_perhead128_env_value(const char* v) noexcept {
    if (!v || !*v) return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-rocm] FATAL: invalid HERD_ROCM_WO_PERHEAD128='%s' "
                 "(expected unset, \"\", '0', or '1')\n",
                 v);
    std::abort();
}

bool rocm_wo_perhead128_enabled() noexcept {
    static const bool enabled =
        rocm_parse_wo_perhead128_env_value(std::getenv("HERD_ROCM_WO_PERHEAD128"));
    return enabled;
}

// === HERD_ROCM_SYM_TP2_AR_FP16 (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:1132) ===
    (void)gm::sym_tp2_parse_rocm_ar_fp16_env_value(std::getenv("HERD_ROCM_SYM_TP2_AR_FP16"));

// === HERD_MUSA_SINGLE_GPU_FAST (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:3318) ===
// Wave X42-B: Fail-closed toggle for single-GPU Whole-Pass Seam & compact U3 VRAM packing (default ON).
static inline bool musa_single_gpu_fastpath_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_SINGLE_GPU_FAST");
        if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] FATAL: invalid HERD_MUSA_SINGLE_GPU_FAST='%s' "
                     "(expected unset, '', '0', or '1'); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}


// === HERD_MUSA_SINGLE_GPU_TRIM_PROMPT (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:3333) ===
// Wave X42-B: Fail-closed toggle for single-GPU U3 prompt_batch trim under --batch --draft (default ON).
static inline bool musa_single_gpu_trim_prompt_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_SINGLE_GPU_TRIM_PROMPT");
        if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] FATAL: invalid HERD_MUSA_SINGLE_GPU_TRIM_PROMPT='%s' "
                     "(expected unset, '', '0', or '1'); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}


// === HERD_ROCM_TP3_ROUTE_TOP8 (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:4769) ===
bool rocm_route_top8_enabled() noexcept {
    static const bool enabled = rocm_opt_in("HERD_ROCM_TP3_ROUTE_TOP8", true);
    return enabled;
}


// === HERD_ROCM_TP3_ROUTE_PLAN (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:4774) ===
bool rocm_route_plan_enabled() noexcept {
    static const bool enabled = rocm_opt_in("HERD_ROCM_TP3_ROUTE_PLAN", true);
    return enabled;
}


// === HERD_MUSA_ATTN_XN_CACHE (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:4814) ===
// Wave L5: Per-layer pre-quantized CompactX(e->xn_) cache shared across consecutive attention/GDN
// projections (e.g., idx_k_proj + wk/wv or multi-projection BGEN/window decode).
// Poka-Yoke anti-stale invariant: e->xn_ reuses the exact same device pointer across all 40 layers,
// so this cache is armed ONLY immediately after q4_gr_read_musa / q4_gr_read_after_write_musa writes
// e->xn_, lives in the isolated top-128 KiB xn_slot of decode_scratch, and is UNCONDITIONALLY
// invalidated on every q4_gr_read*, q4_gr_finish, moe_card, router xn_slot write, lin_raw writing xn_,
// and graph-capture boundary!
// Wave L5 S80 hardware A/B: BGEN B=2 --batch-mtp ran faster with =0 (54.08 vs 53.52 tok/s)
// because inline-FP32 1-launch single projections beat split quant+prequant at n=2.
// Keep opt-in (=1) for A/B reproduction while defaulting OFF for peak S80 throughput.
bool musa_attn_xn_cache_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_ATTN_XN_CACHE");
        return v && v[0] == '1';
    }();
    return on;
}

struct AttnPreQuantXn {
    const Engine* eng = nullptr;
    const float* xn = nullptr;
    void* stream = nullptr;
    void* ds = nullptr;
    int n_in = 0;
    int rows = 0;
    gm::ImmaCompactX cx{};
    bool armed = false;
    bool valid = false;
};

thread_local AttnPreQuantXn g_attn_xn_cache{};

inline void invalidate_attn_xn_cache() noexcept {
    g_attn_xn_cache = {};
}

inline void arm_attn_xn_cache(const Engine* e, const float* out_mixed, int n) noexcept {
    if (musa_attn_xn_cache_enabled() && e && out_mixed && out_mixed == e->xn_ &&
        n >= 1 && n < 32 && e->n_embd_ > 0 && e->st_) {
        g_attn_xn_cache = {e, e->xn_, e->st_, nullptr, e->n_embd_, n, {}, true, false};
    } else {
        g_attn_xn_cache = {};
    }
}

inline bool lookup_or_populate_attn_xn_cache(const Engine* e, const float* x, const void* imma_xq,
                                             int n_in, int rows, void* ds, size_t ds_bytes,
                                             bool allow_populate, gm::ImmaCompactX* out_cx) {
    // Reject external pre-quantized Q8_1 inputs so FP32 e->xn_ cache entries can never alias or poison them.
    if (imma_xq != nullptr || !musa_attn_xn_cache_enabled() || !g_attn_xn_cache.armed || !e || !x || !ds || !out_cx ||
        g_attn_xn_cache.eng != e || g_attn_xn_cache.xn != x || g_attn_xn_cache.stream != e->st_ ||
        g_attn_xn_cache.n_in != n_in || g_attn_xn_cache.rows != rows ||
        ds_bytes < kMoeXnCacheBytes + (size_t(128) << 10)) {
        return false;
    }
    if (g_attn_xn_cache.valid && g_attn_xn_cache.ds == ds) {
        *out_cx = g_attn_xn_cache.cx;
        return true;
    }
    if (!allow_populate) return false;
    void* xn_slot = static_cast<uint8_t*>(ds) + (ds_bytes - kMoeXnCacheBytes);
    gm::ImmaCompactX cx{};
    if (!gm::imma_quant_compact_u8(x, nullptr, n_in, rows, xn_slot, kMoeXnCacheBytes - kMoeSlotBarBytes, e->st_, &cx)) {
        return false;
    }
    g_attn_xn_cache.ds = ds;
    g_attn_xn_cache.cx = cx;
    g_attn_xn_cache.valid = true;
    *out_cx = cx;
    return true;
}


// === HERD_MUSA_ATTN_XN_CACHE (lin_raw U4 caller) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:8026) ===
                if (ds && u4_view.smooth_off == 0u && u4_view.asym_group == 0 && !u4_view.is_u3 && x && x == e->xn_) {
                    gm::ImmaCompactX cached_cx{};
                    if (lookup_or_populate_attn_xn_cache(e, x, imma_xq, u4_view.n_in, rows, ds, ds_bytes,
                                                         /*allow_populate=*/(rows >= 2), &cached_cx)) {
                        if (gm::imma_u4_dense_decode_prequant(u4_view, cached_cx, y, e->st_, w.scale)) {
                            if (y == e->xn_) invalidate_attn_xn_cache();
                            return;
                        }
                    }
                }

// === HERD_MUSA_ATTN_XN_CACHE (lin_raw U8 caller) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:8234) ===
                if (ds && x && x == e->xn_) {
                    gm::ImmaCompactX cached_cx{};
                    if (lookup_or_populate_attn_xn_cache(e, x, imma_xq, imma->n_in, rows, ds, ds_bytes,
                                                         /*allow_populate=*/(rows >= 2), &cached_cx)) {
                        if (gm::imma_u8_decode_prequant(*imma, cached_cx, y, e->st_, w.scale)) {
                            if (y == e->xn_) invalidate_attn_xn_cache();
                            return;
                        }
                    }
                }

// === HERD_MUSA_MOE_DOWN_COMBINE (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/seams.cpp:4943) ===
static bool musa_down_combine_enabled(bool allow_defer) noexcept {
    static const int mode = [] {
        const char* v = std::getenv("HERD_MUSA_MOE_DOWN_COMBINE");
        if (!v || !*v || std::strcmp(v, "auto") == 0) return -1;
        if (std::strcmp(v, "1") == 0) return 1;
        if (std::strcmp(v, "0") == 0) return 0;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_MOE_DOWN_COMBINE='%s' "
                     "(expected auto|1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return mode < 0 ? !allow_defer : mode != 0;
}

// === HERD_MUSA_GDN_PINGPONG (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:4993) ===
// Wave X5-P1: Zero-copy 2-bank GDN/PLE recurrent state ping-pong (HERD_MUSA_GDN_PINGPONG=0|1).
struct RecStateBanks {
    const void* engine = nullptr;
    float* cur = nullptr;
    float* alt = nullptr;
    bool active = false;
};

thread_local RecStateBanks g_rec_state_banks{};

struct RecStateBanksGuard {
    RecStateBanks prev{};
    bool armed = false;
    RecStateBanksGuard() noexcept = default;
    RecStateBanksGuard(const void* engine, float* cur, float* alt, bool enable) noexcept {
        if (enable && engine != nullptr && cur != nullptr && alt != nullptr) {
            prev = g_rec_state_banks;
            g_rec_state_banks = RecStateBanks{engine, cur, alt, true};
            armed = true;
        }
    }
    RecStateBanksGuard(const RecStateBanksGuard&) = delete;
    RecStateBanksGuard& operator=(const RecStateBanksGuard&) = delete;
    RecStateBanksGuard(RecStateBanksGuard&& o) noexcept : prev(o.prev), armed(o.armed) {
        o.armed = false;
    }
    void disarm() noexcept {
        if (armed) {
            g_rec_state_banks = prev;
            armed = false;
        }
    }
    ~RecStateBanksGuard() { disarm(); }
};

extern "C" __attribute__((weak)) bool herd_leapquant_qwen4_rec_pingpong_ready() noexcept;

inline bool musa_leapquant_rec_pingpong_ready() noexcept {
    using ReadyFn = bool (*)() noexcept;
    static const ReadyFn cached_fn = []() noexcept -> ReadyFn {
        if (herd_leapquant_qwen4_rec_pingpong_ready != nullptr) return &herd_leapquant_qwen4_rec_pingpong_ready;
        return reinterpret_cast<ReadyFn>(dlsym(RTLD_DEFAULT, "herd_leapquant_qwen4_rec_pingpong_ready"));
    }();
    const ReadyFn fn =
        (herd_leapquant_qwen4_rec_pingpong_ready != nullptr) ? &herd_leapquant_qwen4_rec_pingpong_ready : cached_fn;
    return (fn != nullptr) && fn();
}

inline bool musa_gdn_pingpong_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_PINGPONG");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_GDN_PINGPONG='%s' "
                     "(expected 0|1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}


// === HERD_MUSA_GDN_DPARITY_PP (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:5070) ===
inline bool musa_gdn_dparity_pp_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_DPARITY_PP");
        if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_GDN_DPARITY_PP='%s' "
                     "(expected 0|1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}


// === HERD_MUSA_GR_R16_SINGLE_LAUNCH (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:6475) ===
// Wave X22-C: Fail-closed toggle for Single-Launch 2-Half GR on rows in [9..16].
// Default ON ("1", "", or unset); "0" falls back to Wave X19-B 2-chunk 8+(n-8); invalid values abort.
static inline bool musa_gr_r16_single_launch_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_R16_SINGLE_LAUNCH");
        if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_GR_R16_SINGLE_LAUNCH='%s' (expected '0' or '1')\n",
                     v);
        std::abort();
    }();
    return enabled;
}


// === HERD_MUSA_ROUTER_SHGU (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:8091) ===
                                    // Wave K (Black Magic 3): Co-launch 32-CTA Router + sh_gate + U4 Shared_GU
                                    // for rows == 1. Default OFF based on 2x MTT S80 A/B (+0.64 ms/step due to
                                    // branch divergence / 512T register pressure vs split kernels); opt-in via =1.
                                    static const bool router_shgu_on = [] {
                                        const char* v = std::getenv("HERD_MUSA_ROUTER_SHGU");
                                        return v && v[0] == '1';
                                    }();
                                    if (router_shgu_on && rows == 1 && q4->n_embd_ == 2048 &&
                                        q4->n_ff_shexp_ == 512 && q4->g_ &&
                                        ((reinterpret_cast<uintptr_t>(q4->g_) & 15u) == 0u) &&
                                        q4->all_cached() && !q4->bell_ && !q4->card_far_ && !q4->opt_.dump
#if defined(__MUSA_BUILD__)
                                        && !gm::tp2_is_ready() && !gm::sym_ep2_is_ready()
#endif
                                    ) {
                                        const Layer& L = q4->layers_[size_t(il)];
                                        const auto* g_u4 = gm::imma_lookup_u4_dense(L.sh_gate.p);
                                        const auto* u_u4 = gm::imma_lookup_u4_dense(L.sh_up.p);
                                        const auto* d_u4 = gm::imma_lookup_u4_dense(L.sh_down.p);
                                        if (g_u4 && u_u4 && d_u4 && !g_u4->is_u3 && !u_u4->is_u3 && !d_u4->is_u3 &&
                                            g_u4->n_in == 2048 && g_u4->n_out == 512 &&
                                            u_u4->n_in == 2048 && u_u4->n_out == 512 &&
                                            d_u4->n_in == 512 && d_u4->n_out == 2048) {
                                            gm::ImmaRouterSharedGuDesc sh_desc{
                                                g_u4->base, g_u4->scales_off, g_u4->wsums_off,
                                                u_u4->base, u_u4->scales_off, u_u4->wsums_off,
                                                q4->g_, q4->clamp_shexp_[size_t(il)],
                                                L.sh_gate.scale, L.sh_up.scale,
                                                imma_moe_slot_bar_in_scratch(ds, ds_bytes)};
                                            if (gm::imma_u8_router_shgate_shgu_r1(
                                                    *imma, shg.p, shg.type == ggml_bf16, sh_desc,
                                                    x, y, q4->sg_, xn_slot, kMoeXnCacheBytes - kMoeSlotBarBytes,
                                                    e->st_, w.scale, &cx)) {
                                                g_moe_xn_cache = {e, e->xn_, rows, cx, true, il, -1, nullptr};
                                                g_moe_xn_cache.sh_gu_done_layer = il;
                                                g_moe_xn_cache.sh_h_buf = q4->g_;
                                                return;
                                            }
                                        }
                                    }

// === HERD_MUSA_MTP_FAST_PICKS (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:8531) ===
bool musa_mtp_fast_picks_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_MTP_FAST_PICKS");
        if (v && *v && (v[1] || (v[0] != '0' && v[0] != '1'))) {
            std::fprintf(stderr, "[herd] invalid HERD_MUSA_MTP_FAST_PICKS='%s' (expected unset, 0, or 1)\n", v); std::abort();
        }
        return !(v && v[0] == '0');
    }();
    return on;
}


// === HERD_MUSA_LMHEAD_FUSED_ARGMAX (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:8542) ===
bool musa_lmhead_fused_argmax_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_LMHEAD_FUSED_ARGMAX");
        if (v && *v && (v[1] || (v[0] != '0' && v[0] != '1'))) {
            std::fprintf(stderr, "[herd] invalid HERD_MUSA_LMHEAD_FUSED_ARGMAX='%s' (expected unset, 0, or 1)\n", v); std::abort();
        }
        return !(v && v[0] == '0');
    }();
    return on;
}


// === HERD_MUSA_DRAFT_ROWS_GRAPH (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:8664) ===
// Wave L5 S80 hardware A/B: Pure MTP nl_ids reached 59.03 tok/s (16.94 ms) with =0 vs 58.70 tok/s with =1
// (ungraphed async draft_rows overlaps cleanly with CPU pick without graph capture overhead).
// Keep opt-in (=1) for A/B reproduction while defaulting OFF for peak S80 throughput.
bool musa_draft_rows_graph_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_DRAFT_ROWS_GRAPH");
        return v && v[0] == '1';
    }();
    return on;
}


// === HERD_MUSA_DRAFT_GRAPH (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:8683) ===
bool musa_draft_graph_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_DRAFT_GRAPH");
        return !(v && v[0] == '0');
    }();
    return on;
}


// === HERD_MUSA_BATCH_MTP (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:8691) ===
bool musa_batch_mtp_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_BATCH_MTP");
        return !(v && v[0] == '0');
    }();
    return on;
}


// === HERD_MUSA_DRAFT_ROWS_GRAPH (musa_q4_draft_rows graphed body (preserve DraftRowsDeviceGuard)) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:15) ===
#if defined(STRATA_USE_HIP)
    if (!gm::sym_pp_enabled_by_env()) {
        original_q4_draft_rows(e, tokens, first, n);
        return;
    }
#endif
    if (!musa_draft_rows_graph_enabled() || !e || !tokens || first < 0 || n < 0 ||
        !e->block_layer_ || !e->opt_.graphs || e->opt_.dump || e->recording_ || e->prompt_scratch_ ||
        e->basinkv_on() || e->kv_ring() > 0 || !e->h_r_ || !e->cur_ || !e->at_ || !e->hn_ ||
        !e->gr_xn_ || !e->r_ || !e->d_enorm_.p || !e->d_hnorm_.p ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->blocks_.size())) {
        original_q4_draft_rows(e, tokens, first, n);
        return;
    }
    const size_t dh = size_t(e->hc_dim_);
    if (first >= n) {
        copy2(e->hn_ + size_t(n) * dh, e->hn_, e->hc_dim_, nullptr, nullptr, 0, e->st_);
        e->ahead_pos_ = -1;
        return;
    }
    constexpr int kDraftRowsMaxM = 4;
    constexpr int kDraftRowsHrBase = 4; // Physically disjoint from draft_step (h_r_[0..1]) & draft_input_q4 (h_r_[0..3])!
    const int m = n - first;
    const int step_cap = std::max(1, std::min(e->buf_rows_ / 2, std::max(1, e->rows_ / std::max(1, e->hc_))));
    if (m < 1 || m > kDraftRowsMaxM || m > step_cap || !e->can_record(m) || (e->pos_ + first + m - 1 >= e->room(m))) {
        original_q4_draft_rows(e, tokens, first, n);
        return;
    }
    for (int j = 0; j < m; ++j) {
        const int32_t tok = tokens[first + j];
        const int64_t pos = e->pos_ + first + j;
        if (tok < 0 || tok >= e->n_vocab_ || e->image_at(pos) || musa_q4_draft_index_needs_axes(e, pos)) {
            original_q4_draft_rows(e, tokens, first, n);
            return;
        }
    }

    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    auto& ring = draft_rows_hr_ring(dev_idx);
    // Wave M10-N3 (Tier A): Use 4 single-row slots (h_r_[4..7], at_slot {2,3,6,7}) when m==1 so B=8
    // k_hit>=3 avoids mid-group CPU event stalls; keep 2 wide 4-row slots (h_r_[4..7]/[8..11], at_slot {2,3}) for m>=2.
    const bool four_slot_m1 = (m == 1) && (e->rows_ >= kDraftRowsHrBase + 4);
    const bool two_slot_wide = (!four_slot_m1) && (e->rows_ >= kDraftRowsHrBase + 2 * kDraftRowsMaxM);
    const int hr_slot = four_slot_m1 ? (ring.next_slot & 3) : (two_slot_wide ? (ring.next_wide & 1) : 0);
    // Maps hr_slot {0,1,2,3} -> at_slot {2,3,6,7}: disjoint from stage1 [0..1] & DRBT [4..5]!
    const int at_slot = 2 + hr_slot + (hr_slot & 2);
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, size_t(m) * 2u);
    if (!h_at) {
        original_q4_draft_rows(e, tokens, first, n);
        return;
    }

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(e->device_);
    struct DevGuard {
        int dev;
        ~DevGuard() { cudaSetDevice(dev); }
    } dg{prev_dev};

    cudaStream_t st = static_cast<cudaStream_t>(e->st_);
    const size_t e_row = size_t(e->n_embd_);
    if (four_slot_m1) {
        if (!ring.ev[hr_slot]) {
            cudaEvent_t ev = nullptr;
            if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) ring.ev[hr_slot] = ev;
        } else if (ring.ev_armed[hr_slot]) {
            (void)cudaEventSynchronize(ring.ev[hr_slot]);
            ring.ev_armed[hr_slot] = false;
        }
        // Guard against prior wide-slot-0 (h_r_[4..7]) H2D still in flight.
        if (ring.ev_wide[0] && ring.ev_wide_armed[0]) {
            (void)cudaEventSynchronize(ring.ev_wide[0]);
            ring.ev_wide_armed[0] = false;
        }
    } else if (two_slot_wide) {
        if (!ring.ev_wide[hr_slot]) {
            cudaEvent_t ev = nullptr;
            if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) ring.ev_wide[hr_slot] = ev;
        } else if (ring.ev_wide_armed[hr_slot]) {
            (void)cudaEventSynchronize(ring.ev_wide[hr_slot]);
            ring.ev_wide_armed[hr_slot] = false;
        }
        // Wide slot 0 shares h_r_[4..7] with 4-slot m==1 ring: wait for any in-flight narrow DMA.
        if (hr_slot == 0) {
            for (int s = 0; s < 4; ++s) {
                if (ring.ev[s] && ring.ev_armed[s]) {
                    (void)cudaEventSynchronize(ring.ev[s]);
                    ring.ev_armed[s] = false;
                }
            }
        }
    } else {
        // When falling back to shared low slot 0 (rows_ < 8/12), sync e->ev_hr_ against draft_step / draft_input_q4.
        if (e->ev_hr_) {
            (void)cudaEventSynchronize(static_cast<cudaEvent_t>(e->ev_hr_));
        }
    }
    const size_t hr_row_off = four_slot_m1 ? size_t(kDraftRowsHrBase + hr_slot)
                                           : (two_slot_wide ? size_t(kDraftRowsHrBase + hr_slot * kDraftRowsMaxM) : 0u);
    float* h_r_dst = e->h_r_ + hr_row_off * e_row;
    for (int j = 0; j < m; ++j) {
        e->input(tokens[first + j], e->pos_ + first + j, h_r_dst + size_t(j) * e_row);
    }
    if (cudaMemcpyAsync(e->cur_, h_r_dst, size_t(m) * e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        cudaSetDevice(prev_dev);
        original_q4_draft_rows(e, tokens, first, n);
        return;
    }
    if (four_slot_m1) {
        if (ring.ev[hr_slot] && cudaEventRecord(ring.ev[hr_slot], st) == cudaSuccess) {
            ring.ev_armed[hr_slot] = true;
        }
        ring.next_slot = (ring.next_slot + 1) & 3;
    } else if (two_slot_wide) {
        if (ring.ev_wide[hr_slot] && cudaEventRecord(ring.ev_wide[hr_slot], st) == cudaSuccess) {
            ring.ev_wide_armed[hr_slot] = true;
        }
        ring.next_wide ^= 1;
    } else if (e->ev_hr_) {
        (void)cudaEventRecord(static_cast<cudaEvent_t>(e->ev_hr_), st);
    }

    // Stage device-side (pos, turn) OUTSIDE the graph using dedicated draft_rows at_slot ({2,3,6,7})!
    gm::sym_pp_wait_h2d_done(dev_idx, at_slot);
    for (int j = 0; j < m; ++j) {
        const int64_t p = e->pos_ + first + j;
        h_at[2 * j] = p;
        h_at[2 * j + 1] = e->turn(p);
    }
    if (cudaMemcpyAsync(e->at_, h_at, size_t(m) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        cudaSetDevice(prev_dev);
        original_q4_draft_rows(e, tokens, first, n);
        return;
    }
    gm::sym_pp_mark_h2d_done(dev_idx, at_slot, e->st_);

    const int il = e->n_layer_;
    std::vector<int> wkey;
    wkey.reserve(6);
    wkey.push_back(0x44525752); // 'DRWR' Whole-Draft-Rows Graph namespace
    wkey.push_back(e->bound_);
    wkey.push_back(first);
    wkey.push_back(n);
    wkey.push_back(e->head_key(il, m));
    wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);

    sym_pp_exec_graph(e, wkey, /*allow_graph=*/true, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        e->whole_rec_ = e->recording_;

        flush_pending_moe_combine();
        g_moe_xn_cache = {};
        g_deferred_shared = {};
        g_allow_defer_moe_combine = false;

        auto& B = e->blocks_[size_t(il)];
        q4_mtp_eh_concat(e->cur_, e->hn_ + size_t(first) * dh,
                         static_cast<const float*>(e->d_enorm_.p),
                         static_cast<const float*>(e->d_hnorm_.p),
                         e->gr_xn_, e->n_embd_, e->hc_, m, e->rms_eps_, e->st_);
        const int total_s = m * e->hc_;
        if (total_s <= e->rows_ && !(e->prompt_lent_ || e->work_lent_)) {
            e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
        } else {
            const int chunk = std::max(1, std::min({8, 31, e->rows_}));
            for (int s = 0; s < total_s; s += chunk) {
                const int ms = std::min(chunk, total_s - s);
                e->lin(e->d_proj_, e->gr_xn_ + size_t(s) * size_t(2 * e->n_embd_),
                       e->r_ + size_t(s) * e_row, ms);
            }
        }
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, m);
        e->block_rows(e->pos_ + first, m);
        copy2(e->hn_ + size_t(n) * dh, e->hn_, e->hc_dim_, nullptr, nullptr, 0, e->st_);
    });
    e->ahead_pos_ = -1;

// === HERD_MUSA_DRAFT_ROWS_GRAPH (sym_pp_draft_rows_batch allow_graph=false) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:14487) ===
    const bool allow_graph = musa_draft_rows_graph_enabled() && e->opt_.graphs && e->can_record(m);
    thread_local std::vector<int> wkey;
    wkey.clear();
    if (allow_graph) {
        wkey.reserve(size_t(3 + 2 * m));
        wkey.push_back(0x44525742); // 'DRWB' Batched Whole-Draft-Rows Graph namespace
        wkey.push_back(m);
        wkey.push_back(((e->prompt_lent_ || e->work_lent_) ? 1 : 0) | (skip_hn_copy ? 2 : 0));
        const bool direct_head_key = !e->basinkv_on() && !e->blocks_[size_t(il)].gdn;
        const int64_t keep_pos = e->pos_;
        for (int k = 0; k < m; ++k) {
            wkey.push_back(seqs[k]);
            if (direct_head_key) {
                wkey.push_back(seq_room_key_for(pos1_arr[k], 1));
            } else {
                e->pos_ = pos1_arr[k];
                wkey.push_back(e->head_key(il, 1));
            }
        }
        if (!direct_head_key) e->pos_ = keep_pos;
    }

    sym_pp_exec_graph(e, wkey, allow_graph, [&] {

// === HERD_ROCM_SYM_TP2_PAR_GRAPH_LAUNCH (sym_tp2_launch_graph_pair) (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:10227) ===
// launches ge0 on GPU0 and ge1 on GPU1 concurrently via SymTp2PeerWorker to eliminate
// cross-GPU BAR2 startup skew; under MUSA or PAR_GRAPH_LAUNCH=0, keeps serial launch.
static inline bool sym_tp2_launch_graph_pair(cudaGraphExec_t ge0, void* st0,
                                             cudaGraphExec_t ge1, void* st1) {
    if (!ge0 || !ge1) return false;
#if defined(STRATA_USE_HIP)
    if (sym_tp2_rocm_par_graph_launch_enabled()) {
        cudaError_t l0 = cudaSuccess;
        cudaError_t l1 = cudaSuccess;
        gm::sym_tp2_run_parallel_with_gpu1(
            [&]() {
                (void)cudaSetDevice(0);
                l0 = cudaGraphLaunch(ge0, static_cast<cudaStream_t>(st0));
            },
            [&]() {
                (void)cudaSetDevice(1);
                l1 = cudaGraphLaunch(ge1, static_cast<cudaStream_t>(st1));
            });
        if (l0 == cudaSuccess && l1 == cudaSuccess) return true;
        (void)cudaGetLastError();
        return false;
    }
#endif
    (void)cudaSetDevice(0);
    const cudaError_t l0 = cudaGraphLaunch(ge0, static_cast<cudaStream_t>(st0));
    (void)cudaSetDevice(1);
    const cudaError_t l1 = cudaGraphLaunch(ge1, static_cast<cudaStream_t>(st1));
    if (l0 == cudaSuccess && l1 == cudaSuccess) return true;
    (void)cudaGetLastError();
    return false;
}

// === HERD_ROCM_TP2_FAST_ORCH (sym_tp2_draft_batch else branch) (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:11411) ===
    } else {
        (void)cudaSetDevice(0);
        for (int k = 0; k < m; ++k) {
            const int sk = seqs[k];
            e0->hold(sk);
            const int64_t p_cur = e0->pos_ + step_i;
            if (p_cur + 1 > e0->opt_.max_context) return false;
            e0->cover(p_cur + 1);
            pos_arr[k] = p_cur;
            turn_arr[k] = e0->turn(pos_arr[k]);
            float* dst = emb_dst0 + size_t(k) * e_row;
            if (!e0->input(tokens[k], pos_arr[k], dst) && scale != 1.f) {
                for (size_t j = 0; j < e_row; ++j) dst[j] *= scale;
            }
            at_dst0[2 * k] = pos_arr[k];
            at_dst0[2 * k + 1] = turn_arr[k];
            h_ptrs0.p[k] = (step_i == 0) ? e0->seq_state(sk, e0->hn_) : (e0->hn_ + size_t(e0->draft_h_floats()));
            rows0[k] = {sk, pos_arr[k], nullptr};
        }

        auto stage_draft = [&](Engine* e) {
            (void)cudaSetDevice(e->device_);
            cudaStream_t st = static_cast<cudaStream_t>(e->st_);
            const float* src_emb = use_pinned ? e->h_r_ : h_emb_fb.data();
            const long long* src_at = use_pinned ? e->h_at_ : h_at;
            (void)cudaMemcpyAsync(e->cur_, src_emb, size_t(m) * e_row * sizeof(float),
                                  cudaMemcpyHostToDevice, st);
            (void)cudaMemcpyAsync(e->at_, src_at, size_t(m) * 2u * sizeof(long long),
                                  cudaMemcpyHostToDevice, st);
            if (use_pinned) sym_tp2_record_hr_event(e);
        };
        gm::sym_tp2_run_parallel_with_gpu1(
            [&]() { stage_draft(e0); },
            [&]() {
                (void)cudaSetDevice(1);
                for (int k = 0; k < m; ++k) {
                    const int sk = seqs[k];
                    e1->hold(sk);
                    e1->cover(pos_arr[k] + 1);
                    h_ptrs1.p[k] = (step_i == 0) ? e1->seq_state(sk, e1->hn_) : (e1->hn_ + size_t(e1->draft_h_floats()));
                    rows1[k] = {sk, pos_arr[k], nullptr};
                }
                if (use_pinned) {
                    std::memcpy(e1->h_r_, e0->h_r_, size_t(m) * e_row * sizeof(float));
                    std::memcpy(e1->h_at_, e0->h_at_, size_t(m) * 2u * sizeof(long long));
                }
                stage_draft(e1);
            });
    }

// === HERD_MUSA_DRW2_GRAPH (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:14593) ===
bool musa_drw2_graph_enabled() noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_DRW2_GRAPH");
        return !(v && v[0] == '0');
    }();
    return enabled;
}


// === HERD_MUSA_DRW2_FUSE_PREP (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:14601) ===
bool musa_drw2_fuse_prep_enabled() noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_DRW2_FUSE_PREP");
        if (!v || !v[0]) return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "[herd-grouped-moe] invalid HERD_MUSA_DRW2_FUSE_PREP='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    return enabled;
}


// === HERD_MUSA_DRW2_DEFER_STEP0 (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:14613) ===
bool musa_drw2_defer_step0_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DRW2_DEFER_STEP0");
        if (!v || !v[0]) return false;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "[herd-grouped-moe] invalid HERD_MUSA_DRW2_DEFER_STEP0='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    return enabled;
}


// === HERD_MUSA_DRW2B (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:14625) ===
bool musa_drw2b_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DRW2B");
        if (!v || !*v || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "[herd-grouped-moe] invalid HERD_MUSA_DRW2B='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    return enabled;
}


// === HERD_MUSA_DRW2B_SINGLEPASS_R16 (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:14639) ===
// Wave X21-C: Fail-closed toggle for single-pass DRW2B_R16 (hit_n<=8, sub_m<=8, tot_m<=16),
// eliminating duplicate 198.7 MB lm_head + ~220 MB blk.40 MoE reads vs 2xDRW2B at B=16.
inline bool musa_drw2b_singlepass_r16_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DRW2B_SINGLEPASS_R16");
        if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-sym-pp] invalid HERD_MUSA_DRW2B_SINGLEPASS_R16='%s' "
                     "(expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}


// === HERD_MUSA_DRW2B_EAGER_WHOLE_REC (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:14655) ===
// Wave X24-A: Fail-closed toggle enabling whole_rec_=true inside sym_pp_draft_rows_and_batch_fused_argmax
// even when allow_graph==false (eager draft), restoring Wave G1 musa_moe_router, SharedAppend,
// moe_sum_later, and deferred MoE combine into d_hc_head_ GR.
inline bool musa_drw2b_eager_whole_rec_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_DRW2B_EAGER_WHOLE_REC");
    if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr,
                 "[herd-sym-pp] invalid HERD_MUSA_DRW2B_EAGER_WHOLE_REC='%s' "
                 "(expected 1|0); refusing to guess\n",
                 v);
    std::abort();
}


// === HERD_MUSA_DRW2B_COMBO_H2D (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:14669) ===
// Wave X35-B: Fail-closed opt-in toggle coalescing DRW2B 3x H2D (cur_, at_, hptrs) into 1x contiguous 131456 B H2D.
// Default OFF after S80 b16_288 ABAB clean check (OFF avg 320.25 vs ON avg 316.66 tok/s despite h2d 0.421->0.193 ms
// and b4_mix +8.5 tok/s; cold d_drw2b_combo page + fixed 131KB copy offset the H2D win at B=16); retained opt-in.
inline bool musa_drw2b_combo_h2d_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_DRW2B_COMBO_H2D");
    if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::fprintf(stderr,
                 "[herd-sym-pp] invalid HERD_MUSA_DRW2B_COMBO_H2D='%s' "
                 "(expected 1|0); refusing to guess\n",
                 v);
    std::abort();
}


// === HERD_MUSA_DRW2B_D2H_STREAM (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:14683) ===
// Wave X35-B: Fail-closed opt-in toggle offloading DRW2B 64B picks D2H onto GPU1 dma_st[1].
// Default OFF after S80 A/B showed dma_st[1] waiting on st1 serialized dual-GPU P2P transfers (st1 +1.04 ms);
// retained fail-closed opt-in.
inline bool musa_drw2b_d2h_stream_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_DRW2B_D2H_STREAM");
    if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::fprintf(stderr,
                 "[herd-sym-pp] invalid HERD_MUSA_DRW2B_D2H_STREAM='%s' "
                 "(expected 1|0); refusing to guess\n",
                 v);
    std::abort();
}


// === HERD_MUSA_DRW2B_COMBO_H2D (drw2b combo_h2d branch) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:14989) ===
    float* combo_cur = nullptr;
    long long* combo_at = nullptr;
    const float* const* d_h_ptrs = nullptr;
    bool used_combo_h2d = false;
    float* h_combo_emb =
        (musa_drw2b_combo_h2d_enabled() && dev_idx == 1 && e_row == 2048u)
            ? gm::sym_pp_drw2b_combo_begin(slot_bit)
            : nullptr;

    float* h_emb_dst = h_combo_emb ? h_combo_emb : h_drw2b_emb[dev_idx][slot_bit];
    for (int k = 0; k < hit_n; ++k) {
        e->embed(hit_toks[k], h_emb_dst + size_t(k) * e_row);
    }
    for (int k = 0; k < sub_m; ++k) {
        e->embed(sub_toks[k], h_emb_dst + size_t(hit_n + k) * e_row);
    }
    if (drw2b_prof.active) {
        t_prof_1 = ProfClock::now();
        prof_embed_us = std::chrono::duration<double, std::micro>(t_prof_1 - t_prof_0).count();
    }
    drw2b_prof.mark(0);
    if (h_combo_emb) {
        if (!gm::sym_pp_drw2b_combo_stage16(slot_bit, h_ptrs16, tot_m, all_pos, all_turn,
                                            e->st_, &combo_cur, &combo_at, &d_h_ptrs)) {
            return false;
        }
        used_combo_h2d = true;
    } else {
        if (cudaMemcpyAsync(e->cur_, h_emb_dst, size_t(tot_m) * e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (cudaEventRecord(ev_drw2b_emb[dev_idx][slot_bit], st) != cudaSuccess) {
            (void)cudaGetLastError();
            ev_drw2b_emb_unusable[dev_idx][slot_bit] = true;
            return false;
        }
        ev_drw2b_emb_armed[dev_idx][slot_bit] = true;

        const int at_slot = 4 + slot_bit;
        long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, size_t(tot_m) * 2u);
        if (!h_at) return false;
        gm::sym_pp_wait_h2d_done(dev_idx, at_slot);
        for (int i = 0; i < tot_m; ++i) {
            h_at[2 * i] = all_pos[i];
            h_at[2 * i + 1] = all_turn[i];
        }
        if (cudaMemcpyAsync(e->at_, h_at, size_t(tot_m) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        gm::sym_pp_mark_h2d_done(dev_idx, at_slot, e->st_);

        if (tot_m <= 8) {
            gm::SymMtpHPtrs8 h_ptrs8{};
            for (int k = 0; k < tot_m; ++k) h_ptrs8.p[k] = h_ptrs16.p[k];
            if (!gm::sym_pp_stage_drw2b_hptrs(slot_bit, h_ptrs8, tot_m, e->st_, &d_h_ptrs)) {
                return false;
            }
        } else {
            if (!gm::sym_pp_stage_drw2b_hptrs16(slot_bit, h_ptrs16, tot_m, e->st_, &d_h_ptrs)) {
                return false;
            }
        }
    }

// === HERD_MUSA_DRW2B_D2H_STREAM (drw2b combo_ptr_guard + use_async_d2h) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:15081) ===
    const bool use_async_d2h =
        (musa_drw2b_d2h_stream_enabled() && !allow_graph && dev_idx == 1 && !drw2b_prof.active);
    struct Drw2bComboPtrGuard {
        Qwen4* q4;
        float* saved_cur;
        long long* saved_at;
        bool active;
        ~Drw2bComboPtrGuard() {
            if (active) {
                q4->cur_ = saved_cur;
                q4->at_ = saved_at;
            }
        }
    } combo_ptr_guard{e, e->cur_, e->at_, used_combo_h2d};
    if (used_combo_h2d) {
        e->cur_ = combo_cur;
        e->at_ = combo_at;
    }

// === HERD_MUSA_DRW2B_D2H_STREAM (drw2b async d2h tail) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:15235) ===
        if (!use_async_d2h) {
            (void)cudaMemcpyAsync(h_dst, d_dst, size_t(sub_m) * sizeof(*h_dst), cudaMemcpyDeviceToHost, st);
        }
        drw2b_prof.mark(12);
    });
    if (use_async_d2h) {
        if (!gm::sym_pp_drw2b_d2h_async(slot_bit, h_dst, d_dst, size_t(sub_m) * sizeof(*h_dst), e->st_)) {
            if (cudaMemcpyAsync(h_dst, d_dst, size_t(sub_m) * sizeof(*h_dst), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
        }
    }

// === HERD_ROCM_TP3_QSA_PAIR (rocm_opt_in + pair_room + qsa_pair) (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:20615) ===
bool rocm_opt_in(const char* name, bool default_on) noexcept {
    const char* value = std::getenv(name);
    if (!value || !*value) return default_on;
    if (std::strcmp(value, "0") == 0) return false;
    if (std::strcmp(value, "1") == 0) return true;
    std::fprintf(stderr, "[herd-rocm] FATAL: invalid %s='%s' (expected 0 or 1)\n", name, value);
    std::abort();
}

bool rocm_tp3_pair_room_enabled() noexcept {
    static const bool enabled = rocm_opt_in("HERD_ROCM_TP3_PAIR_ROOM", true);
    return enabled;
}

bool rocm_tp3_qsa_pair_enabled() noexcept {
    static const bool enabled = rocm_opt_in("HERD_ROCM_TP3_QSA_PAIR", true) &&
                                rocm_opt_in("HERD_ROCM_QSA_TOPK", true) && rocm_opt_in("HERD_ROCM_QSA_ATTEND", true);
    return enabled;
}


// === HERD_ROCM_GDN_SEQS_SPLIT_COLS (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:20703) ===
void rocm_gdn_hook(Qwen4* e, Qwen4::Block& b, int n) {
    static const bool split = [] {
        const char* v = std::getenv("HERD_ROCM_GDN_SEQS_SPLIT_COLS");
        return v && *v && std::strcmp(v, "0") != 0;
    }();
    if (split || !try_q4_gdn_r4(e, b, n)) q4_gdn_prof_seam(e, b, n);
}

// === HERD_ROCM_QSA_TOPK (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:20739) ===
    if (!rocm_opt_in("HERD_ROCM_QSA_TOPK", true)) return false;

// === HERD_ROCM_QSA_ATTEND (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:20748) ===
    if (!rocm_opt_in("HERD_ROCM_QSA_ATTEND", true)) return false;

// === HERD_ROCM_TP3_COMMIT_GRAPH (register_seams eager ROCm resolvers) (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:20774) ===
#if defined(STRATA_USE_HIP)
    (void)rocm_route_top8_enabled();
    (void)rocm_route_plan_enabled();
    (void)sym_tp2_rocm_batch_commit_enabled();
    (void)sym_tp2_rocm_par_graph_launch_enabled();
    (void)rocm_defer_mulsig_enabled();
    (void)rocm_mtp_batch_copy_enabled();
    (void)rocm_ar_gr_prep_enabled();
    (void)rocm_tp3_gr_u8_enabled();
    (void)rocm_tp2_fast_orch_enabled();
    (void)rocm_wo_perhead128_enabled();
    (void)rocm_tp3_pair_room_enabled();
    (void)rocm_tp3_qsa_pair_enabled();
    (void)gm::tp3_dc::resolve_strict_bool_flag(
        gm::tp3_dc::kEnvCommitGraph, std::getenv(gm::tp3_dc::kEnvCommitGraph));
    (void)gm::tp3_dc::resolve_strict_bool_flag(
        gm::tp3_dc::kEnvDraftQsaPair, std::getenv(gm::tp3_dc::kEnvDraftQsaPair));
    (void)gm::tp3_dc::resolve_strict_bool_flag(
        gm::tp3_dc::kEnvDraftSkipDeadShared, std::getenv(gm::tp3_dc::kEnvDraftSkipDeadShared));
    (void)gm::tp3_dc::resolve_strict_bool_flag(
        gm::tp3_dc::kEnvDraftParallelPrologue, std::getenv(gm::tp3_dc::kEnvDraftParallelPrologue));
#endif

// === HERD_ROCM_GDN_R4_COMPACT (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:20883) ===
         herd::raw(rocm_opt_in("HERD_ROCM_GDN_R4_COMPACT", true) ? &rocm_gdn_hook : &q4_gdn_prof_seam),

// === HERD_ROCM_SYM_TP3_GRAPH (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:26233) ===
static inline bool sym_tp3_rocm_graph_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_ROCM_SYM_TP3_GRAPH");
        if (!v || !*v) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "[herd-sym-tp3] FATAL: invalid HERD_ROCM_SYM_TP3_GRAPH=%s\n", v);
        std::abort();
    }();
    return on;
}


// === HERD_ROCM_TP3_GRAPH_PLE_OUTSIDE (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:26245) ===
static inline bool sym_tp3_rocm_graph_ple_outside_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_ROCM_TP3_GRAPH_PLE_OUTSIDE");
        if (!v || !*v) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "[herd-sym-tp3] FATAL: invalid HERD_ROCM_TP3_GRAPH_PLE_OUTSIDE=%s\n", v);
        std::abort();
    }();
    return on;
}


// === HERD_ROCM_TP3_GRAPH_VKEY_AT (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:26257) ===
static inline int sym_tp3_rocm_graph_vkey_at_mode() noexcept {
    static const int mode = [] {
        const char* v = std::getenv("HERD_ROCM_TP3_GRAPH_VKEY_AT");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return 0;
        if (v[0] == '1' && v[1] == '\0') return 3;
        if (v[0] == 'v' && v[1] == '\0') return 1;
        if (v[0] == 'd' && v[1] == '\0') return 2;
        std::fprintf(stderr, "[herd-sym-tp3] FATAL: invalid HERD_ROCM_TP3_GRAPH_VKEY_AT=%s\n", v);
        std::abort();
    }();
    return mode;
}


// === HERD_ROCM_TP3_REUSE_ANCHOR_EMBED (TP3 reuse_anchor + 4 tp3_dc::kEnv* getters) (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:26301) ===
static bool sym_tp3_reuse_anchor_embed_enabled() noexcept {
    static const bool kOn = []() {
        const char* v = std::getenv("HERD_ROCM_TP3_REUSE_ANCHOR_EMBED");
        if (!v || v[0] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_TP3_REUSE_ANCHOR_EMBED='%s' (expected unset, empty, '0', or '1')\n", v);
        std::abort();
    }();
    return kOn;
}

static inline bool sym_tp3_commit_graph_enabled() noexcept {
    static const bool kOn = gm::tp3_dc::resolve_strict_bool_flag(
        gm::tp3_dc::kEnvCommitGraph, std::getenv(gm::tp3_dc::kEnvCommitGraph));
    return kOn;
}

static inline bool sym_tp3_draft_qsa_pair_enabled() noexcept {
    static const bool kOn = gm::tp3_dc::resolve_strict_bool_flag(
        gm::tp3_dc::kEnvDraftQsaPair, std::getenv(gm::tp3_dc::kEnvDraftQsaPair));
    return kOn;
}

static inline bool sym_tp3_draft_skip_dead_shared_enabled() noexcept {
    static const bool kOn = gm::tp3_dc::resolve_strict_bool_flag(
        gm::tp3_dc::kEnvDraftSkipDeadShared, std::getenv(gm::tp3_dc::kEnvDraftSkipDeadShared));
    return kOn;
}

static inline bool sym_tp3_draft_parallel_prologue_enabled() noexcept {
    static const bool kOn = gm::tp3_dc::resolve_strict_bool_flag(
        gm::tp3_dc::kEnvDraftParallelPrologue, std::getenv(gm::tp3_dc::kEnvDraftParallelPrologue));
    return kOn;
}


// === HERD_ROCM_TP3_DRAFT_PARALLEL_PROLOGUE (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:26859) ===
    const bool parallel_prologue = sym_tp3_draft_parallel_prologue_enabled();
    // Bind main-thread address of thread_local `rows` before parallel 3-rank dispatch:
    // C++ `[&]` does not capture thread_local variables, so writing `rows[r][k]` inside
    // sym_tp3_run_parallel_3 workers silently writes worker-private TLS instead of main `rows`.
    Engine::Row (*const rows_shared)[kMaxDraftM] = rows;
    auto prepare_draft_rank = [&](int r) {
        if (use_draft_pin && r > 0) {
            std::memcpy(dpin[r]->emb, dpin[0]->emb, need_floats * sizeof(float));
            std::memcpy(dpin[r]->at, dpin[0]->at, size_t(m) * 2u * sizeof(long long));
        }
        tp3_check(cudaSetDevice(r), "TP3: SetDevice failed");
        for (int k = 0; k < m; ++k) {
            const int sk = seqs[k];
            trio[r]->hold(sk);
            trio[r]->cover(pos_arr[k] + 1);
            h_ptrs[r].p[k] = trio[r]->seq_state(sk, trio[r]->hn_);
            rows_shared[r][k] = {sk, pos_arr[k], nullptr};
        }
        cudaStream_t st = static_cast<cudaStream_t>(trio[r]->st_);
        const float* src_emb = use_draft_pin ? dpin[r]->emb : h_emb_fb.data();
        const long long* src_at = use_draft_pin ? dpin[r]->at : h_at_fb;
        if (cudaMemcpyAsync(trio[r]->cur_, src_emb, need_floats * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(trio[r]->at_, src_at, size_t(m) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            throw std::runtime_error("TP3: draft upload failed");
        }
        if (use_draft_pin && dpin[r]->ev) {
            tp3_check(cudaEventRecord(dpin[r]->ev, st), "TP3: EventRecord failed");
        }
    };
    if (parallel_prologue) {
        gm::sym_tp3_run_parallel_3(
            [&]() { prepare_draft_rank(0); },
            [&]() { prepare_draft_rank(1); },
            [&]() { prepare_draft_rank(2); });
    } else {
        if (use_draft_pin) {
            for (int r = 1; r < 3; ++r) {
                std::memcpy(dpin[r]->emb, dpin[0]->emb, need_floats * sizeof(float));
                std::memcpy(dpin[r]->at, dpin[0]->at, size_t(m) * 2u * sizeof(long long));
            }
        }
        for (int r = 0; r < 3; ++r) {
            tp3_check(cudaSetDevice(r), "TP3: SetDevice failed");
            for (int k = 0; k < m; ++k) {
                const int sk = seqs[k];
                trio[r]->hold(sk);
                trio[r]->cover(pos_arr[k] + 1);
                h_ptrs[r].p[k] = trio[r]->seq_state(sk, trio[r]->hn_);
                rows[r][k] = {sk, pos_arr[k], nullptr};
            }
            cudaStream_t st = static_cast<cudaStream_t>(trio[r]->st_);
            const float* src_emb = use_draft_pin ? dpin[r]->emb : h_emb_fb.data();
            const long long* src_at = use_draft_pin ? dpin[r]->at : h_at_fb;
            if (cudaMemcpyAsync(trio[r]->cur_, src_emb, need_floats * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(trio[r]->at_, src_at, size_t(m) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
                throw std::runtime_error("TP3: draft upload failed");
            }
            if (use_draft_pin && dpin[r]->ev) {
                tp3_check(cudaEventRecord(dpin[r]->ev, st), "TP3: EventRecord failed");
            }
        }
    }

// === HERD_ROCM_TP3_ASYNC_COMMIT (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:27111) ===
    static const bool tp3_async_commit = []() {
        const char* v = std::getenv("HERD_ROCM_TP3_ASYNC_COMMIT");
        if (!v || v[0] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "FATAL: invalid HERD_ROCM_TP3_ASYNC_COMMIT='%s' (expected 0 or 1)\n", v);
        std::abort();
    }();

// === HERD_MUSA_SKIP_P2P_STREAM_DESTROY (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:28619) ===
    static const bool skip_p2p_st_destroy = [] {
        const char* v = std::getenv("HERD_MUSA_SKIP_P2P_STREAM_DESTROY");
        return !(v && v[0] == '0');
    }();
    if (skip_p2p_st_destroy && s_sym_pp_ever_active.load(std::memory_order_relaxed)) {

// === HERD_MUSA_GDN_FUSE_CONV_SEQS4 (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:28800) ===
// Wave CDM-9C2: Strict config switch for prequantized multi-seq GDN O-07 fusion (rows in 2..8, n_seq in 1..4).
static inline bool musa_gdn_fuse_conv_seqs4_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_FUSE_CONV_SEQS4");
        if (!v || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_GDN_FUSE_CONV_SEQS4='%s' "
                     "(expected 1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}


// === HERD_ROCM_GDN_FUSE_CONV_SEQS8 (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:28888) ===
// Wave R12-C: Strict fail-closed config switch for ROCm HIP multi-seq GDN O-07 fusion (rows in 2..16, n_seq in 1..8).
static inline bool rocm_gdn_fuse_conv_seqs8_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_ROCM_GDN_FUSE_CONV_SEQS8");
        if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-rocm] invalid HERD_ROCM_GDN_FUSE_CONV_SEQS8='%s' "
                     "(expected unset|\"\"|1|0); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}


// === HERD_MUSA_GDN_FUSE_CONV_EPILOGUE (6x GDN conv_gates bridges) (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:28645) ===
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_FUSE_CONV_EPILOGUE");
        return !v || v[0] != '0';
    }();

// === HERD_MUSA_QSA_FUSE_MIXED4_PREP (ABI-safe stub for herd_imma_qsa_mixed_prep_rN) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:28978) ===
    // Wave M8 S80真机证伪: 87-CTA (91-93 VGPR + 4x-6x straggler) 默认开启反亏 -6.3..-9.3 tok/s
    // (M8_sp21_all 97.60 vs M8_sp21_qsa_off 106.91; g1_math 50.41 vs 56.71)，改为 opt-in (`=1` 开启)。
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_QSA_FUSE_MIXED4_PREP");
        return v && v[0] == '1';
    }();
    if (!enabled || !wq_p || !wk_p || !wv_p || !x || !qg_out || !q_out ||
        !k_codes || !k_scales || !v_codes || !v_scales || !stream) {
        return false;
    }
    if ((rows < 1 || rows > 3) || wq_n_in != 2048 || wk_n_in != 2048 || wv_n_in != 2048) return false;
    if (wq_n_out != 8192 || wk_n_out != 512 || wv_n_out != 512) return false;
    const bool has_idx = (idx_block > 0 && widx_p != nullptr);
    if (idx_block > 0) {
        if (!has_idx || widx_n_in != 2048 || widx_n_out != 128 || idx_block > 31) return false;
        if (!idx_k_norm || !idx_raw_ring || !idx_pool) return false;
    }

    auto resolve_mat = [](const void* p, float scale, int n_in, int n_out, gm::ImmaGrMatDesc& out) -> bool {
        if (!p || gm::tp2_lookup_dense(p)) return false;
        if (const gm::ImmaU4DenseMeta* u4 = gm::imma_lookup_u4_dense(p)) {
            if (u4->is_u3 || u4->smooth_off != 0 || u4->n_in != n_in || u4->n_out != n_out) return false;
            out = {u4->base, u4->scales_off, u4->wsums_off, u4->n_in, u4->n_out,
                   (u4->n_out_padded > 0) ? u4->n_out_padded : u4->n_out, true, scale, false};
            return true;
        }
        if (const gm::ImmaU8Meta* u8 = gm::imma_lookup_u8(p)) {
            if (u8->n_in != n_in || u8->n_out != n_out) return false;
            out = {u8->base, u8->scales_off, u8->wsums_off, u8->n_in, u8->n_out,
                   (u8->n_out_padded > 0) ? u8->n_out_padded : u8->n_out, false, scale, false};
            return true;
        }
        return false;
    };

    gm::ImmaQsaMixedPrepDesc desc{};
    if (!resolve_mat(wq_p, wq_scale, wq_n_in, wq_n_out, desc.wq)) return false;
    if (!resolve_mat(wk_p, wk_scale, wk_n_in, wk_n_out, desc.wk)) return false;
    if (!resolve_mat(wv_p, wv_scale, wv_n_in, wv_n_out, desc.wv)) return false;
    if (has_idx) {
        if (!resolve_mat(widx_p, widx_scale, widx_n_in, widx_n_out, desc.widx)) return false;
    }
    desc.has_idx = has_idx;
    desc.x = x;
    desc.qg_out = qg_out;
    desc.q_out = q_out;
    desc.q_norm = q_norm;
    desc.k_norm = k_norm;
    desc.k_codes = static_cast<uint8_t*>(k_codes);
    desc.k_scales = k_scales;
    desc.v_codes = static_cast<uint8_t*>(v_codes);
    desc.v_scales = v_scales;
    desc.idx_k_norm = idx_k_norm;
    desc.idx_raw_ring = idx_raw_ring;
    desc.idx_pool = idx_pool;
    desc.idx_block = idx_block;
    desc.n_rot = n_rot;
    desc.theta_scale = theta_scale;
    desc.pos = pos;
    desc.turn0 = turn0;
    desc.rows = rows;
    desc.eps = eps;
    desc.at = at;
    desc.hot_k = hot_k;
    desc.hot_v = hot_v;
    if (rows == 3) {
        // Host 2+1 decomposition: the fused kernel hard-codes 1/2 accumulators per
        // row, so rows 0..1 go through the r2 leg unchanged and row 2 through the
        // r1 leg on row-offset pointers (x row stride 2048, qg_out row stride
        // 8192, q_out row stride 4096, at pairs stride 2). Per-row quantize/dot
        // order and position/turn derivation (pos/at) match the r2/r1 paths.
        desc.rows = 2;
        if (!gm::imma_qsa_mixed_prep_rN(desc, stream)) return false;
        desc.rows = 1;
        desc.x = x + size_t(2) * 2048;
        desc.qg_out = qg_out + 16384;
        desc.q_out = q_out + 8192;
        desc.pos = pos + 2;
        desc.turn0 = turn0 + 2;
        desc.at = at ? at + 4 : nullptr;
        return gm::imma_qsa_mixed_prep_rN(desc, stream);
    }
    return gm::imma_qsa_mixed_prep_rN(desc, stream);
}

// === HERD_MUSA_GDN_PINGPONG (ABI-safe stub for herd_imma_rec_state_banks) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:29103) ===
extern "C" __attribute__((visibility("default"))) bool herd_imma_rec_state_banks(
    const void* engine, float** out_cur_base, float** out_alt_base) noexcept {
    if (!g_rec_state_banks.active || engine == nullptr || engine != g_rec_state_banks.engine ||
        g_rec_state_banks.cur == nullptr || g_rec_state_banks.alt == nullptr) {
        return false;
    }
    if (out_cur_base) *out_cur_base = g_rec_state_banks.cur;
    if (out_alt_base) *out_alt_base = g_rec_state_banks.alt;
    return true;
}

// === HERD_ROCM_TP3_SKIP_DEAD_SHARED (with HERD_ROCM_TP3_SHARED_STREAM) (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:1711) ===
                static const bool skip_dead_shared_tp3 = []() {
                    const char* v = std::getenv("HERD_ROCM_TP3_SKIP_DEAD_SHARED");
                    if (!v || v[0] == '\0') return true;
                    if (v[0] == '0' && v[1] == '\0') return false;
                    if (v[0] == '1' && v[1] == '\0') return true;
                    std::fprintf(stderr, "FATAL: invalid HERD_ROCM_TP3_SKIP_DEAD_SHARED='%s' (expected 0 or 1)\n", v);
                    std::abort();
                }();
                static const bool tp3_shared_stream = []() {
                    const char* v = std::getenv("HERD_ROCM_TP3_SHARED_STREAM");
                    if (!v || v[0] == '\0') return true;
                    if (v[0] == '0' && v[1] == '\0') return false;
                    if (v[0] == '1' && v[1] == '\0') return true;
                    std::fprintf(stderr, "FATAL: invalid HERD_ROCM_TP3_SHARED_STREAM='%s' (expected 0 or 1)\n", v);
                    std::abort();
                }();
                const bool run_sh_here = !(skip_dead_shared_tp3 && tp3_eng_pf && !tp3_eng_pf->geom.run_shared);

// === HERD_MUSA_IMMA_HC (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/seams.cpp:2869) ===
    // HERD_MUSA_IMMA_HC: "u8" (default, preserves exact HC gate quality), "u4", or "0" (off)
    static const int hc_mode = [] {
        const char* v = std::getenv("HERD_MUSA_IMMA_HC");
        if (!v || !*v || std::strcmp(v, "u8") == 0 || std::strcmp(v, "1") == 0) return 8;
        if (std::strcmp(v, "u4") == 0) return 4;
        return 0;
    }();

// === HERD_MUSA_DRAFT_DENSE_U8 (with HERD_MUSA_DRAFT_BLK40_U4=0) (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/seams.cpp:2895) ===
    // Wave K (MTP accuracy guard) + Wave M4-F1 (selective blk.40 U4):
    // Keep nextn.eh_proj [4096,2048] strictly in lossless IMMA U8 (crushing it collapsed acceptance to 0-20%).
    // Setting HERD_MUSA_DRAFT_BLK40_U4=1 (or HERD_MUSA_DRAFT_DENSE_U8=eh) keeps nextn.* (and blk.40.hc_* via hc_mode)
    // in U8 while letting blk.40 attn_q/attn_output/_shexp use U4 (-14.2 MiB + unlocks SharedAppend & PendingMulSigmoid).
    static const int draft_dense_u8_mode = [] {
        if (const char* v = std::getenv("HERD_MUSA_DRAFT_BLK40_U4"); v && v[0] == '0' && v[1] == '\0') return 1;
        if (const char* v = std::getenv("HERD_MUSA_DRAFT_BLK40_U4"); v && v[0] == '1' && v[1] == '\0') return 2;
        const char* v = std::getenv("HERD_MUSA_DRAFT_DENSE_U8");
        if (v && v[0] == '0') return 0;
        if (v && v[0] == '1' && v[1] == '\0') return 1;
        if (v && v[0] == 'e' && v[1] == 'h' && v[2] == '\0') return 2;
        // Wave X9-B S80 real-hardware A/B guard: stacking BLK40_U4=1 with default WO_PERHEAD128=1
        // drops MTP acc_pct by -3.3..-18.0 pp (6/6 workloads regress -0.6%..-15.6%); keep default
        // mode 1 (lossless U8 draft block), opt-in mode 2 via HERD_MUSA_DRAFT_BLK40_U4=1 or =eh.
        return 1;
    }();
    const bool draft_dense_u8_on = (draft_dense_u8_mode >= 1);

// === HERD_MUSA_GR_U4_ASYM (with U3_DENSE=1, U3_WQKV=0, GR_U4_ASYM_UP_GROUP=0, GR_SMOOTH_U4=1) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:2973) ===
    // Wave I: Zero-LUT 3-Bit U3_g256 (0.391 B/param, +0.19 dB vs U4 per-row!) on output.weight (lm_head:
    // 720 -> 507 us @ 391.8 GB/s, -213 us on GPU1!). attn_qkv_gate stays on 40-reg Wave H U4 by default
    // (opt in via HERD_MUSA_U3_WQKV=1 to save an extra 82 MiB VRAM).
    static const bool u3_dense_on = [] {
        const char* v = std::getenv("HERD_MUSA_U3_DENSE");
        return !(v && v[0] == '0');
    }();
    static const bool u3_wqkv_on = [] {
        const char* v = std::getenv("HERD_MUSA_U3_WQKV");
        return v && v[0] == '1';
    }();
    const bool u3_candidate =
        use_u4 && u3_dense_on && int(n_in) == 2048 && gm::imma_u3_eligible_shape(int(n_in), n_out_pad) &&
        (is_output || (u3_wqkv_on && name.find("attn_qkv_gate") != std::string::npos));
    constexpr bool use_tp2 = false;
    // Wave CDM-12: Lossless Asymmetric Group-Quantized U4 (asym_g64 / asym_g128) + S8 Inject Tail
    // strictly scoped to blk.0..39.hc_* (excludes output_hc_* and blk.40/nextn draft block).
    static const int gr_u4_asym_group = []() -> int {
        const char* v = std::getenv("HERD_MUSA_GR_U4_ASYM");
        if (!v || v[0] == '\0' || std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0) return 0;
        if (std::strcmp(v, "1") == 0 || std::strcmp(v, "g64") == 0) return 64;
        if (std::strcmp(v, "g128") == 0) return 128;
        std::fprintf(stderr,
                     "[herd-imma-u4] FATAL: invalid HERD_MUSA_GR_U4_ASYM='%s' (expected unset, 0, off, 1, g64, or g128)\n",
                     v);
        std::abort();
    }();
    // Wave X64 D1-A: Optional fail-closed up-projection group override (e.g. g128 + UP_GROUP=64 -> d128u64).
    static const int gr_u4_asym_up_group = []() -> int {
        const char* v = std::getenv("HERD_MUSA_GR_U4_ASYM_UP_GROUP");
        if (!v || v[0] == '\0' || std::strcmp(v, "0") == 0) return 0;
        if (std::strcmp(v, "64") == 0 || std::strcmp(v, "g64") == 0) return 64;
        if (std::strcmp(v, "128") == 0 || std::strcmp(v, "g128") == 0) return 128;
        std::fprintf(stderr,
                     "[herd-imma-u4] FATAL: invalid HERD_MUSA_GR_U4_ASYM_UP_GROUP='%s' (expected unset, 0, 64, g64, 128, or g128)\n",
                     v);
        std::abort();
    }();
    const int eff_gr_u4_asym_group =
        (gr_u4_asym_group == 128 && !is_hc_down && gr_u4_asym_up_group == 64)
            ? 64
            : gr_u4_asym_group;
    const bool use_gr_u4_asym =
        (gr_u4_asym_group == 64 || gr_u4_asym_group == 128) &&
        is_hc && !is_draft_block && (name.rfind("blk.", 0) == 0) &&
        !use_tp2 && (int(n_in) >= 256) && ((int(n_in) & 127) == 0) && (int(n_out) >= 64);
    const gm::ImmaGrAsymLayout asym_lay =
        (use_gr_u4_asym && eff_gr_u4_asym_group != gr_u4_asym_group)
            ? gm::imma_gr_asym_layout(int(n_in), int(n_out), eff_gr_u4_asym_group)
            : (use_gr_u4_asym ? gm::imma_gr_asym_layout(int(n_in), int(n_out), gr_u4_asym_group)
                              : gm::ImmaGrAsymLayout{});
    // Wave K (Black Magic 5B): Lossless SmoothQuant U4 for Hyper-Connection hc_*_down[_inject]
    // (stores invertible FP16 per-channel scales at smooth_off, keeping w_norm & gr_xn 100% untouched!).
    static const bool gr_smooth_u4_on = [] {
        const char* v = std::getenv("HERD_MUSA_GR_SMOOTH_U4");
        return !(v && v[0] == '0');
    }();
    const bool use_u3 = u3_candidate && !use_tp2 && !use_gr_u4_asym;
    const bool use_smooth_u4 = !use_gr_u4_asym && use_u4 && !use_u3 && !use_tp2 && gr_smooth_u4_on && is_hc_down && int(n_in) == 8192;
    const int local_rows = use_tp2 ? int(n_out / 2) : n_out_pad;
    const size_t out = use_gr_u4_asym ? asym_lay.total_bytes
                                      : (use_u3 ? gm::imma_u3_bytes(int(n_in), local_rows)
                                                : (use_smooth_u4 ? gm::imma_u4_smooth_bytes(int(n_in), local_rows)
                                                                 : (use_u4 ? gm::imma_u4_bytes(int(n_in), local_rows)
                                                                           : gm::imma_u8_bytes(int(n_in), local_rows))));

// === HERD_MUSA_GR_U4_ASYM (pack_slice asym branch) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:3098) ===
        if (use_gr_u4_asym) {
            const int real_rows = int(n_out);
            std::vector<float> f_full(size_t(real_rows) * size_t(n_in));
            for (int row = 0; row < real_rows; ++row) {
                float* row_dst = f_full.data() + size_t(row) * size_t(n_in);
                const uint8_t* row_src = src + size_t(row) * in_row;
                if (t->type == ggml_f32) {
                    std::memcpy(row_dst, row_src, size_t(n_in) * sizeof(float));
                } else if (t->type == ggml_bf16) {
                    const auto* h = reinterpret_cast<const uint16_t*>(row_src);
                    for (int64_t j = 0; j < n_in; ++j) {
                        uint32_t bits = uint32_t(h[j]) << 16;
                        float val = 0.0f;
                        std::memcpy(&val, &bits, sizeof(float));
                        row_dst[j] = val;
                    }
                } else if (!strata::quant::dequant_row(static_cast<strata::quant::Type>(t->type), row_src, row_dst, n_in)) {
                    std::memset(row_dst, 0, size_t(n_in) * sizeof(float));
                }
            }
            const bool pack_ok = (eff_gr_u4_asym_group != gr_u4_asym_group)
                ? gm::imma_gr_asym_pack_host(f_full.data(), int(n_in), real_rows, eff_gr_u4_asym_group, packed_out.data())
                : gm::imma_gr_asym_pack_host(f_full.data(), int(n_in), real_rows, gr_u4_asym_group, packed_out.data());
            if (!pack_ok) {
                throw std::runtime_error("musa_upload_as: imma_gr_asym_pack_host failed for " + t->name);
            }
            return;
        }

// === HERD_MUSA_GR_U4_ASYM (register asym meta branch) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:3231) ===
    if (use_gr_u4_asym) {
        gm::ImmaU4DenseMeta meta{};
        meta.base = dst_dev;
        meta.n_in = int(n_in);
        meta.n_out = int(n_out);
        meta.n_out_padded = n_out_pad;
        meta.scales_off = asym_lay.meta_off;
        meta.wsums_off = 0u;
        meta.total_bytes = out;
        meta.orig_type = t->type;
        meta.is_u3 = false;
        meta.smooth_off = 0u;
        meta.asym_group = gr_u4_asym_group;
        if (eff_gr_u4_asym_group != gr_u4_asym_group) meta.asym_group = eff_gr_u4_asym_group;
        meta.u8_tail_rows = asym_lay.tail_rows;
        meta.tail_off = asym_lay.tail_off;
        meta.tail_scales_off = asym_lay.tail_scales_off;
        gm::imma_register_u4_dense(meta);
    } else if (use_u3) {

// === HERD_MUSA_PERMUTE_EXPERTS (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:4179) ===
    // Wave K (Black Magic 4): Deterministic Fisher-Yates physical slot permutation per layer to break
    // GDDR6 channel/bank hot-spots across co-activated experts while keeping 100% bit-exact routing.
    // Disable via HERD_MUSA_PERMUTE_EXPERTS=0 for A/B benchmarking.
    static const bool permute_experts = [] {
        const char* v = std::getenv("HERD_MUSA_PERMUTE_EXPERTS");
        return !(v && v[0] == '0');
    }();

// === HERD_MUSA_U3_KEEP_U4_EDGES (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:4238) ===
    // Wave X64 D1-B: Fail-closed parser for HERD_MUSA_U3_KEEP_U4_EDGES=F,L (or single K -> K,K).
    int u3_keep_u4_front = 0;
    int u3_keep_u4_back = 0;
    [&]() noexcept {
        const char* v = std::getenv("HERD_MUSA_U3_KEEP_U4_EDGES");
        if (!v || !v[0]) return;
        auto parse_nonneg = [](const char* s, const char* end_ptr, int& out) noexcept -> bool {
            if (!s || s >= end_ptr) return false;
            long long acc = 0;
            for (const char* p = s; p < end_ptr; ++p) {
                if (*p < '0' || *p > '9') return false;
                acc = acc * 10 + (*p - '0');
                if (acc > 1024) return false;
            }
            out = static_cast<int>(acc);
            return true;
        };
        const char* comma = std::strchr(v, ',');
        int f = 0, b = 0;
        bool ok = false;
        if (!comma) {
            ok = parse_nonneg(v, v + std::strlen(v), f);
            b = f;
        } else if (!std::strchr(comma + 1, ',')) {
            ok = parse_nonneg(v, comma, f) && parse_nonneg(comma + 1, v + std::strlen(v), b);
        }
        if (!ok) {
            std::fprintf(stderr,
                         "[herd-u3] WARN: invalid HERD_MUSA_U3_KEEP_U4_EDGES='%s' "
                         "(expected 'K' or 'F,L' non-negative ints); failing closed to 0,0\n",
                         v);
            return;
        }
        u3_keep_u4_front = f;
        u3_keep_u4_back = b;
    }();
    if (u3_keep_u4_front > 0 || u3_keep_u4_back > 0) {
        const int u3_lo = u3_keep_u4_front;
        const int u3_hi = std::max(u3_lo, e->n_layer_ - u3_keep_u4_back);
        std::fprintf(stderr, "[herd-u3] dev=%d keep_u4_edges=(%d,%d) -> u3_main_layers=[%d, %d)\n",
                     e->device_, u3_keep_u4_front, u3_keep_u4_back, u3_lo, u3_hi);
    }

// === HERD_MUSA_MOE_TOPK (with HERD_MUSA_MOE_PROB_THRESH=0.0f) (MAKE_UNCONDITIONAL_VAL, features/grouped-moe/src/seams.cpp:5342) ===
            static const bool moe_prune_active = []() {
                const char* tk = std::getenv("HERD_MUSA_MOE_TOPK");
                const char* th = std::getenv("HERD_MUSA_MOE_PROB_THRESH");
                int max_k = 8;
                if (tk && tk[0]) {
                    char* end = nullptr;
                    const long k = std::strtol(tk, &end, 10);
                    if (end != tk && *end == '\0') {
                        max_k = int(k < 1 ? 1 : (k > 8 ? 8 : k));
                    }
                }
                float prob_thresh = 0.0f;
                if (th && th[0]) {
                    char* end = nullptr;
                    const float t = std::strtof(th, &end);
                    if (end != th && *end == '\0' && std::isfinite(t) && t > 0.0f) {
                        prob_thresh = t;
                    }
                }
                return max_k < 8 || prob_thresh > 0.0f;
            }();
            const bool can_inline_route =
                !already_routed &&
                !moe_prune_active &&

// === HERD_MUSA_GR_SINGLEPASS_DOWN (with HERD_MUSA_GR_64CTA_FUSE) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:6826) ===
    static const bool gr_singlepass_on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_SINGLEPASS_DOWN");
        if (!v) return false;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_SINGLEPASS_DOWN='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    static const bool gr_64cta_fuse_on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_64CTA_FUSE");
        if (!v || !v[0] || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_64CTA_FUSE='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();

// === HERD_MUSA_GR_64CTA_FUSE (sp_ok/f64_ok dead calls (preserve r8_imma_ok)) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:6942) ===
            const bool sp_ok = gr_singlepass_on && gm::imma_gr_singlepass_norm_down_and_up_gate_mean(
                wd, wu, r_io_c, block_out_c, prev_inj_c, static_cast<const float*>(w.norm.p),
                gr_xn_c, gr_lo_c, out_inj_c, out_mixed_c,
                hc_lr, n_embd, hc, rn, e->rms_eps_, wp_c, fused_inj,
                mc_p, ds, work_bytes, e->st_);
            const bool f64_ok = !sp_ok && gr_64cta_fuse_on && gm::imma_gr_64cta_fused_norm_down_and_up_gate_mean(
                wd, wu, r_io_c, block_out_c, prev_inj_c, static_cast<const float*>(w.norm.p),
                gr_xn_c, gr_lo_c, out_inj_c, out_mixed_c,
                hc_lr, n_embd, hc, rn, e->rms_eps_, wp_c, fused_inj,
                mc_p, ds, work_bytes, e->st_);
            // §7.17.1 真机隔离：GR R8 IMMA rows 2..4 回退（b2 -5.49、b4 -7.34 tok/s），rows=8 大赢（+3.39）；门槛收窄至 rn>=5（§7.17.3 待办2）。
            const bool r8_imma_ok = !sp_ok && !f64_ok && rn >= 5 && rn <= 8 && !wd.is_u4 && !wu.is_u4 &&
                gm::imma_gr_r8_imma_norm_down_and_up_gate_mean(
                    wd, wu, r_io_c, block_out_c, prev_inj_c, static_cast<const float*>(w.norm.p),
                    gr_xn_c, gr_lo_c, out_inj_c, out_mixed_c,
                    hc_lr, n_embd, hc, rn, e->rms_eps_, wp_c, fused_inj,
                    mc_p, ds, work_bytes, e->st_);
            const bool chunk_ok = sp_ok || f64_ok || r8_imma_ok || gm::imma_gr_fused_norm_down_and_up_gate_mean(

// === HERD_MUSA_MIXED_R8 (with HERD_MUSA_MIXED_R4) (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:7735) ===
                static const bool mixed_r4_on = [] {
                    const char* v = std::getenv("HERD_MUSA_MIXED_R4");
                    return !(v && v[0] == '0');
                }();
                static const bool mixed_r8_on = [] {
                    const char* v = std::getenv("HERD_MUSA_MIXED_R8");
                    return !(v && v[0] == '0');
                }();
                const int max_inline_rows = mixed_r8_on ? 8 : (mixed_r4_on ? 4 : 2);
#if defined(STRATA_USE_HIP)
                const int max_mixed_rows = mixed_r8_on ? 16 : max_inline_rows;
#else
                const int max_mixed_rows = max_inline_rows;
#endif

// === HERD_MUSA_BATCHED_DRAFT (sym_pp_draft_batch_fused_argmax) (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:13782) ===
    static const bool batched_draft_on = [] {
        const char* v = std::getenv("HERD_MUSA_BATCHED_DRAFT");
        return !(v && v[0] == '0');
    }();
    if (!mtp_draft_on || !batched_draft_on || !e || !seqs || !tokens || !d_dst || !h_dst ||

// === HERD_MUSA_BATCHED_DRAFT_ROWS (sym_pp_draft_rows_batch) (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:14330) ===
    static const bool batched_drwr_on = [] {
        const char* v = std::getenv("HERD_MUSA_BATCHED_DRAFT_ROWS");
        return !(v && v[0] == '0');
    }();
    constexpr int kDraftRowsMaxM = 4;
    constexpr int kDraftRowsHrBase = 4;
    if (!batched_drwr_on || !e || !seqs || !toks_at_1 || m < 1 || m > kDraftRowsMaxM ||

// === HERD_MUSA_BATCHED_DRAFT (drw2b entry) (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:13782) ===
    static const bool batched_draft_on = [] {
        const char* v = std::getenv("HERD_MUSA_BATCHED_DRAFT");
        return !(v && v[0] == '0');
    }();
    static const bool batched_drwr_on = [] {
        const char* v = std::getenv("HERD_MUSA_BATCHED_DRAFT_ROWS");
        return !(v && v[0] == '0');
    }();
    static const bool fp16_kv_env_on = [] {
        const char* v = std::getenv("HERD_MUSA_QSA_FP16_KV");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    if (!mtp_draft_on || !batched_draft_on || !batched_drwr_on || !fp16_kv_env_on ||

// === HERD_MUSA_U8_EH_COMPACT (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:14762) ===
    static const bool eh_compact_env_on = [] {
        const char* v = std::getenv("HERD_MUSA_U8_EH_COMPACT");
        return !(v && v[0] == '0');
    }();
    const size_t work_b = imma_work_scratch_bytes(lds_b);
    const bool gr_xn_fits = (tot_m <= std::max(1, e->buf_rows_ / 2));
    if (!gr_xn_fits && (!eh_compact_env_on || gm::imma_compact_x_bytes(4096, total_s) > work_b)) {

// === HERD_MUSA_B2_WLEN3 / HERD_MUSA_B2_HYBRID_MAX_WLEN / HERD_MUSA_B2_MTP_STEPS / HERD_MUSA_DRFT2_DEV_EMBED (multi-step 2step/3step drafters) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:15496) ===
// Wave X3-C: Control for device-resident tok_embd + 0-bubble 2-step single-Graph draft (DRFT2 / DRW2S2).
// Default ON when wlen=3 is active; "0" falls back cleanly to legacy 2-sync host-staged 2-step draft;
// invalid values fail closed.
bool musa_drft2_dev_embed_enabled() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("HERD_MUSA_DRFT2_DEV_EMBED");
        if (!v || !*v || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_DRFT2_DEV_EMBED='%s' (expected '0' or '1')\n", v);
        std::abort();
    }();
    return enabled;
}

// Wave X13-A: Fail-closed toggles for B=2 Hybrid Multi-Step Speculative Decode (wlen=4..8, MTP K=1..3 + Suffix).
// Kept strictly orthogonal to legacy HERD_MUSA_B2_SUFFIX_* and HERD_MUSA_B2_WLEN3 (0 impact when unset/"0").
int musa_b2_hybrid_max_wlen() noexcept {
    static const int val = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_B2_HYBRID_MAX_WLEN");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return 0;
        if (v[0] >= '4' && v[0] <= '8' && v[1] == '\0') return int(v[0] - '0');
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_B2_HYBRID_MAX_WLEN='%s' (expected 0 or 4..8)\n",
                     v);
        std::abort();
    }();
    return val;
}

int musa_b2_mtp_steps() noexcept {
    static const int val = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_B2_MTP_STEPS");
        if (!v || !*v || (v[0] == '1' && v[1] == '\0')) return 1;
        if (v[0] == '2' && v[1] == '\0') return 2;
        if (v[0] == '3' && v[1] == '\0') return 3;
        std::fprintf(stderr,
                     "FATAL: invalid HERD_MUSA_B2_MTP_STEPS='%s' (expected 1|2|3)\n",
                     v);
        std::abort();
    }();
    return val;
}

// Wave X13-A: DRY token-table provisioning helper for 3-step single-graph draft (keeps 2-step audit orthogonal).
static bool sym_pp_ensure_b2_hybrid_tok_table(Qwen4* e, int dr) {
    return gm::sym_pp_dev_embed_ensure(e->device_, e->tok_embd_, e->tok_type_, e->tok_row_, dr, e->n_embd_);
}

// DRY helper shared by DRFT2 & DRW2S2: runs device-side embed gather from d_dst0->token + in-place
// at_[0..1] advance, then executes step1 (using own_src = hn_ + 5*dh, defer_head=true) -> d_dst1,
// followed by ONE contiguous 16 B D2H copy d_dst0[0..1] -> h_dst0[0..1].
static void sym_pp_exec_draft_step1_in_graph(Qwen4* e, int il, int64_t pos1, int dr,
                                             int src_at_row, float* own_src,
                                             const gm::ImmaU4DenseMeta* out_u4,
                                             void* lds, size_t lds_b,
                                             Likeliest* d_dst0, Likeliest* h_dst0) {
    static_assert(offsetof(Likeliest, token) == 0 && sizeof(Likeliest) == 8,
                  "Likeliest must start with int32_t token and occupy 8 bytes for 16 B contiguous D2H");
    const size_t e_row = size_t(e->n_embd_);
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);
    Layer& L = e->layers_[size_t(il)];
    auto& B = e->blocks_[size_t(il)];

    if (!gm::sym_pp_dev_embed_from_pick(e->device_, d_dst0, e->cur_, e->at_, src_at_row, e->st_)) {
        throw std::runtime_error("DRFT2/DRW2S2 failed to launch sym_pp_dev_embed_from_pick");
    }

    e->moe_left_ = false;
    e->moe_left_scale_ = nullptr;
    g_moe_xn_cache = {};
    g_deferred_shared = {};
    g_allow_defer_moe_combine = false;

    q4_mtp_eh_concat(e->cur_, own_src,
                     static_cast<const float*>(e->d_enorm_.p),
                     static_cast<const float*>(e->d_hnorm_.p),
                     e->gr_xn_, e->n_embd_, e->hc_, 1, e->rms_eps_, e->st_);
    const int total_s = e->hc_;
    if (total_s <= e->rows_ && !(e->prompt_lent_ || e->work_lent_)) {
        e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
    } else {
        const int chunk = std::max(1, std::min({8, 31, e->rows_}));
        for (int s = 0; s < total_s; s += chunk) {
            const int ms = std::min(chunk, total_s - s);
            e->lin(e->d_proj_, e->gr_xn_ + size_t(s) * size_t(2 * e->n_embd_),
                   e->r_ + size_t(s) * e_row, ms);
        }
    }
    e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 1);
    e->block_attend(pos1, 1);
    e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
    e->moe_router(L, 1);
    e->moe_shared(L, il, 1);
    e->tok_ = nullptr;
    const bool defer_head1 = (!e->df2_ && !e->opt_.dump);
    g_allow_defer_moe_combine = defer_head1;
    if (!e->moe_card(L, il, 1, false, -1, 0, false)) {
        if (e->moe(L, il, 1)) e->moe_add(1);
    }
    e->layer_tail(L, il, 1);
    g_allow_defer_moe_combine = false;
    e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
    flush_pending_moe_combine();

    Likeliest* d_dst1 = d_dst0 + 1;
    if (!musa_draft_lmhead_argmax_dispatch(e, out_u4, e->xn_, 1, d_dst1, lds, imma_work_scratch_bytes(lds_b), e->st_, e->output_.scale, dr)) {
        Dev head = e->output_;
        head.n_out = dr;
        e->lin(head, e->xn_, e->logits_, 1, e->xq_);
        e->finish_logits(e->logits_, 1);
        if (!gm::likeliest_rows_musa(e->logits_, dr, 1, d_dst1,
                                     lds, imma_work_scratch_bytes(lds_b), e->st_)) {
            likeliest(e->logits_, dr, d_dst1, e->st_);
        }
    }
    if (cudaMemcpyAsync(h_dst0, d_dst0, 2u * sizeof(*h_dst0), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        throw std::runtime_error("DRFT2/DRW2S2 failed to copy 16 B draft picks");
    }
}

// Wave X13-A: Generic chained blk.40 step helper for 3-step single-graph DRFT3 / DRW2S3.
static void sym_pp_exec_b2_hybrid_step_in_graph(Qwen4* e, int il, int64_t pos_step, int dr,
                                                int src_at_row, float* own_src,
                                                const gm::ImmaU4DenseMeta* out_u4,
                                                void* lds, size_t lds_b,
                                                Likeliest* d_src_pick, Likeliest* d_out_pick,
                                                bool save_own_out) {
    const size_t e_row = size_t(e->n_embd_);
    const size_t dh = size_t(e->hc_dim_);
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);
    Layer& L = e->layers_[size_t(il)];
    auto& B = e->blocks_[size_t(il)];

    if (!gm::sym_pp_dev_embed_from_pick(e->device_, d_src_pick, e->cur_, e->at_, src_at_row, e->st_)) {
        throw std::runtime_error("DRFT3/DRW2S3 failed to launch sym_pp_dev_embed_from_pick");
    }

    e->moe_left_ = false;
    e->moe_left_scale_ = nullptr;
    g_moe_xn_cache = {};
    g_deferred_shared = {};
    g_allow_defer_moe_combine = false;

    q4_mtp_eh_concat(e->cur_, own_src,
                     static_cast<const float*>(e->d_enorm_.p),
                     static_cast<const float*>(e->d_hnorm_.p),
                     e->gr_xn_, e->n_embd_, e->hc_, 1, e->rms_eps_, e->st_);
    const int total_s = e->hc_;
    if (total_s <= e->rows_ && !(e->prompt_lent_ || e->work_lent_)) {
        e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
    } else {
        const int chunk = std::max(1, std::min({8, 31, e->rows_}));
        for (int s = 0; s < total_s; s += chunk) {
            const int ms = std::min(chunk, total_s - s);
            e->lin(e->d_proj_, e->gr_xn_ + size_t(s) * size_t(2 * e->n_embd_),
                   e->r_ + size_t(s) * e_row, ms);
        }
    }
    e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 1);
    e->block_attend(pos_step, 1);
    e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
    e->moe_router(L, 1);
    e->moe_shared(L, il, 1);
    e->tok_ = nullptr;
    const bool defer_head = (!save_own_out && !e->df2_ && !e->opt_.dump);
    g_allow_defer_moe_combine = defer_head;
    if (!e->moe_card(L, il, 1, false, -1, 0, false)) {
        if (e->moe(L, il, 1)) e->moe_add(1);
    }
    e->layer_tail(L, il, 1);
    g_allow_defer_moe_combine = false;
    if (save_own_out) {
        flush_pending_moe_combine();
        (void)cudaMemcpyAsync(own_src, e->r_, dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
    }
    e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
    flush_pending_moe_combine();

    if (!musa_draft_lmhead_argmax_dispatch(e, out_u4, e->xn_, 1, d_out_pick, lds, imma_work_scratch_bytes(lds_b), e->st_, e->output_.scale, dr)) {
        Dev head = e->output_;
        head.n_out = dr;
        e->lin(head, e->xn_, e->logits_, 1, e->xq_);
        e->finish_logits(e->logits_, 1);
        if (!gm::likeliest_rows_musa(e->logits_, dr, 1, d_out_pick,
                                     lds, imma_work_scratch_bytes(lds_b), e->st_)) {
            likeliest(e->logits_, dr, d_out_pick, e->st_);
        }
    }
}

// Wave X3-C (Case C - DRFT2): Zero-host-sync 2-step single MUSA Graph (step0 -> dev_embed -> step1 -> 16B D2H).
// Eliminates the mid-draft ev_dr CPU sync, host embedding round-trip, and GPU1 idle bubble before stage1(nxt).
bool sym_pp_draft_2step_dev_embed_argmax(Qwen4* e, int32_t tok0,
                                         Likeliest* d_dst0, Likeliest* h_dst0,
                                         int dst0_slot, int host_slot) {
    static const bool mtp_draft_on = [] {
        const char* v = std::getenv("HERD_MUSA_MTP_DRAFT");
        return !(v && v[0] == '0');
    }();
    if (!musa_drft2_dev_embed_enabled() || !mtp_draft_on ||
        !e || !e->all_cached() || !e->opt_.graphs || e->opt_.dump || e->recording_ || e->prompt_scratch_ ||
        !e->block_layer_ || e->basinkv_on() || e->kv_ring() != 0 ||
        !e->hn_ || !e->h_r_ || !e->cur_ || !e->at_ || !e->gr_xn_ || !e->r_ ||
        !e->d_enorm_.p || !e->d_hnorm_.p || !d_dst0 || !h_dst0 ||
        e->bell_ || e->card_far_ || e->card_rows() < e->n_used_ ||
        e->rows_ < 6 || e->opt_.window < 3 ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->layers_.size()) || e->n_layer_ >= int(e->blocks_.size()) ||
        !e->layers_[size_t(e->n_layer_)].moe ||
        gm::imma_lookup_u4_experts(e, e->n_layer_) == nullptr ||
        musa_layer_slots(e, e->n_layer_) == nullptr) {
        return false;
    }

    const int64_t pos0 = e->pos_;
    const int64_t pos1 = pos0 + 1;
    if (pos1 + 1 > e->opt_.max_context || tok0 < 0 || tok0 >= e->n_vocab_) return false;
    if (e->image_at(pos0) || e->image_at(pos1)) return false;
    int64_t turns_first = 0;
    if (e->turns(pos0, 2, &turns_first) != nullptr) return false;
    if (e->turn(pos1) != e->turn(pos0) + 1) return false;

    size_t lds_b = 0;
    void* lds = gm::imma_lookup_decode_scratch(e, &lds_b);
    const auto* out_u4 = gm::imma_lookup_u4_dense(e->output_.p);
    if (!out_u4 || !out_u4->is_u3 || !lds) return false;

    const int il = e->n_layer_;
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    if (!gm::sym_pp_dev_embed_ensure(e->device_, e->tok_embd_, e->tok_type_, e->tok_row_, dr, e->n_embd_)) {
        return false;
    }

    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int at_slot = (host_slot >= 0) ? (host_slot & 1) : 0;
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, 2u);
    if (!h_at) return false;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != e->device_) cudaSetDevice(e->device_);
    struct DevGuard {
        int dev;
        int cur;
        ~DevGuard() {
            if (dev != cur) cudaSetDevice(dev);
        }
    } dg{prev_dev, e->device_};

    e->cover(pos0 + 2);
    if (!e->can_record(1) || pos1 >= e->room(1) || e->prompt_lent_ || e->work_lent_) return false;

    const size_t e_row = size_t(e->n_embd_);
    const size_t dh = size_t(e->hc_dim_);
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);

    const int hr_slot = (host_slot >= 0 && host_slot < 2) ? (2 + host_slot) : 2;
    float* h_r_ptr = e->h_r_ + size_t(hr_slot) * e_row;
    gm::sym_pp_wait_h2d_done(dev_idx, at_slot);
    e->input(tok0, pos0, h_r_ptr);
    if (cudaMemcpyAsync(e->cur_, h_r_ptr, e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    h_at[0] = pos0;
    h_at[1] = e->turn(pos0);
    if (cudaMemcpyAsync(e->at_, h_at, 2u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    gm::sym_pp_mark_h2d_done(dev_idx, at_slot, e->st_);

    std::vector<int> wkey;
    wkey.reserve(8);
    wkey.push_back(0x44524632); // 'DRF2' Zero-Host-Sync 2-Step Whole-Draft Graph
    wkey.push_back(e->bound_);
    wkey.push_back(e->head_key(il, 1));
    wkey.push_back(e->head_key(il, 2));
    wkey.push_back(dr);
    wkey.push_back(dst0_slot);
    wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);
    wkey.push_back(e->df2_ ? 1 : 0);

    sym_pp_exec_graph(e, wkey, /*allow_graph=*/true, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        e->whole_rec_ = e->recording_;

        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        g_moe_xn_cache = {};
        g_deferred_shared = {};
        g_allow_defer_moe_combine = false;

        Layer& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];
        // Strict zero-overlap own slot: hn_[5] never aliases hn_[0..4] (guarded by e->rows_ >= 6).
        float* own = e->hn_ + 5u * dh;

        e->moe_left_ = false;
        e->moe_left_scale_ = nullptr;
        q4_mtp_eh_concat(e->cur_, e->hn_,
                         static_cast<const float*>(e->d_enorm_.p),
                         static_cast<const float*>(e->d_hnorm_.p),
                         e->gr_xn_, e->n_embd_, e->hc_, 1, e->rms_eps_, e->st_);
        const int total_s = e->hc_;
        if (total_s <= e->rows_ && !(e->prompt_lent_ || e->work_lent_)) {
            e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
        } else {
            const int chunk = std::max(1, std::min({8, 31, e->rows_}));
            for (int s = 0; s < total_s; s += chunk) {
                const int ms = std::min(chunk, total_s - s);
                e->lin(e->d_proj_, e->gr_xn_ + size_t(s) * size_t(2 * e->n_embd_),
                       e->r_ + size_t(s) * e_row, ms);
            }
        }
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 1);
        e->block_attend(pos0, 1);
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
        e->moe_router(L, 1);
        e->moe_shared(L, il, 1);
        e->tok_ = nullptr;
        g_allow_defer_moe_combine = false;
        if (!e->moe_card(L, il, 1, false, -1, 0, false)) {
            if (e->moe(L, il, 1)) e->moe_add(1);
        }
        e->layer_tail(L, il, 1);
        flush_pending_moe_combine();
        (void)cudaMemcpyAsync(own, e->r_, dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
        flush_pending_moe_combine();

        if (!musa_draft_lmhead_argmax_dispatch(e, out_u4, e->xn_, 1, d_dst0, lds, imma_work_scratch_bytes(lds_b), e->st_, e->output_.scale, dr)) {
            Dev head = e->output_;
            head.n_out = dr;
            e->lin(head, e->xn_, e->logits_, 1, e->xq_);
            e->finish_logits(e->logits_, 1);
            if (!gm::likeliest_rows_musa(e->logits_, dr, 1, d_dst0,
                                         lds, imma_work_scratch_bytes(lds_b), e->st_)) {
                likeliest(e->logits_, dr, d_dst0, e->st_);
            }
        }

        // Chain step1 entirely on GPU1 without host sync (at_[0..1] += 1 in place from row 0).
        sym_pp_exec_draft_step1_in_graph(e, il, pos1, dr, /*src_at_row=*/0, own,
                                         out_u4, lds, lds_b, d_dst0, h_dst0);
    });
    return true;
}

// Wave X3-C (Case B - DRW2S2): Merged DRWR(m=1) + step0 + dev_embed + step1 single GPU1 MUSA Graph.
bool sym_pp_draft_rows1_2step_dev_embed_argmax(Qwen4* e, int32_t tok_keep, int32_t tok_next,
                                               Likeliest* d_dst0, Likeliest* h_dst0,
                                               int dst0_slot, int host_slot) {
    static const bool mtp_draft_on = [] {
        const char* v = std::getenv("HERD_MUSA_MTP_DRAFT");
        return !(v && v[0] == '0');
    }();
    if (!musa_drft2_dev_embed_enabled() ||        !mtp_draft_on || !e || !e->all_cached() || !e->opt_.graphs || e->opt_.dump ||
        e->recording_ || e->prompt_scratch_ || !e->block_layer_ || e->basinkv_on() || e->kv_ring() != 0 ||
        !e->hn_ || !e->h_r_ || !e->cur_ || !e->at_ || !e->gr_xn_ || !e->r_ ||
        !e->d_enorm_.p || !e->d_hnorm_.p || !d_dst0 || !h_dst0 ||
        e->bell_ || e->card_far_ || e->card_rows() < e->n_used_ ||
        e->rows_ < 6 || e->opt_.window < 3 ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->layers_.size()) || e->n_layer_ >= int(e->blocks_.size()) ||
        !e->layers_[size_t(e->n_layer_)].moe ||
        gm::imma_lookup_u4_experts(e, e->n_layer_) == nullptr ||
        musa_layer_slots(e, e->n_layer_) == nullptr) {
        return false;
    }

    constexpr int kDraftRowsHrBase = 4;
    constexpr int kDraftRowsMaxM = 4;
    const int step_cap = std::max(1, std::min(e->buf_rows_ / 2, std::max(1, e->rows_ / std::max(1, e->hc_))));
    if (e->rows_ < kDraftRowsHrBase + 2 * kDraftRowsMaxM || step_cap < 2) return false;

    const int64_t pos_keep = e->pos_ + 1;
    const int64_t pos_next = e->pos_ + 2;
    const int64_t pos_step1 = e->pos_ + 3;
    if (pos_step1 + 1 > e->opt_.max_context) return false;
    if (tok_keep < 0 || tok_keep >= e->n_vocab_ || tok_next < 0 || tok_next >= e->n_vocab_) return false;
    if (e->image_at(pos_keep) || e->image_at(pos_next) || e->image_at(pos_step1)) return false;
    int64_t turns_first = 0;
    if (e->turns(pos_keep, 3, &turns_first) != nullptr) return false;
    if (e->turn(pos_step1) != e->turn(pos_next) + 1) return false;

    size_t lds_b = 0;
    void* lds = gm::imma_lookup_decode_scratch(e, &lds_b);
    const auto* out_u4 = gm::imma_lookup_u4_dense(e->output_.p);
    if (!out_u4 || !out_u4->is_u3 || !lds) return false;

    const int il = e->n_layer_;
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    if (!gm::sym_pp_dev_embed_ensure(e->device_, e->tok_embd_, e->tok_type_, e->tok_row_, dr, e->n_embd_)) {
        return false;
    }

    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int at_slot = 2 + (host_slot & 1);
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, 4u);
    if (!h_at) return false;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != e->device_) cudaSetDevice(e->device_);
    struct DevGuard {
        int dev;
        int cur;
        ~DevGuard() {
            if (dev != cur) cudaSetDevice(dev);
        }
    } dg{prev_dev, e->device_};

    e->cover(pos_next + 2);
    if (!e->can_record(1) || pos_step1 >= e->room(1) || e->prompt_lent_ || e->work_lent_) return false;

    const size_t e_row = size_t(e->n_embd_);
    const size_t dh = size_t(e->hc_dim_);
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);

    const size_t hr_row_off = size_t(kDraftRowsHrBase + (host_slot & 1) * kDraftRowsMaxM);
    float* h_r_dst = e->h_r_ + hr_row_off * e_row;
    e->input(tok_keep, pos_keep, h_r_dst);
    e->input(tok_next, pos_next, h_r_dst + e_row);
    if (cudaMemcpyAsync(e->cur_, h_r_dst, 2u * e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    h_at[0] = pos_keep;
    h_at[1] = e->turn(pos_keep);
    h_at[2] = pos_next;
    h_at[3] = e->turn(pos_next);
    if (cudaMemcpyAsync(e->at_, h_at, 4u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        throw std::runtime_error("DRW2S2 failed to stage positions");
    }

    std::vector<int> wkey;
    wkey.reserve(8);
    wkey.push_back(0x44525733); // 'DRW3' Merged DRW2 + dev_embed + step1 single Graph
    wkey.push_back(e->bound_);
    wkey.push_back(e->head_key(il, 1));
    wkey.push_back(e->head_key(il, 2));
    wkey.push_back(dr);
    wkey.push_back(dst0_slot);
    wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);
    wkey.push_back(e->df2_ ? 1 : 0);

    sym_pp_exec_graph(e, wkey, /*allow_graph=*/true, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        e->whole_rec_ = e->recording_;

        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        g_moe_xn_cache = {};
        g_deferred_shared = {};
        g_allow_defer_moe_combine = false;

        Layer& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];
        auto run_d_proj = [&](int total_s) {
            if (total_s <= e->rows_) {
                e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
            } else {
                const int chunk = std::max(1, std::min({8, 31, e->rows_}));
                for (int s = 0; s < total_s; s += chunk) {
                    const int ms = std::min(chunk, total_s - s);
                    e->lin(e->d_proj_, e->gr_xn_ + size_t(s) * size_t(2 * e->n_embd_),
                           e->r_ + size_t(s) * e_row, ms);
                }
            }
        };

        struct PhaseBShiftGuard {
            Qwen4* q4;
            long long* saved_at;
            float* saved_r;
            float* saved_xn;
            float* saved_inj_attn;
            ~PhaseBShiftGuard() {
                q4->at_ = saved_at;
                q4->r_ = saved_r;
                q4->xn_ = saved_xn;
                q4->gr_inj_attn_ = saved_inj_attn;
            }
        } pb_guard{e, e->at_, e->r_, e->xn_, e->gr_inj_attn_};

        q4_mtp_eh_concat(e->cur_, e->hn_ + dh,
                         static_cast<const float*>(e->d_enorm_.p),
                         static_cast<const float*>(e->d_hnorm_.p),
                         e->gr_xn_, e->n_embd_, e->hc_, 2, e->rms_eps_, e->st_);
        run_d_proj(2 * e->hc_);
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 2);
        const bool drw2_fused_prep =
            herd_q4_drw2_prep_pair && herd_q4_drw2_attend_row1 &&
            herd_q4_drw2_prep_pair(e, il, pos_keep);
        if (!drw2_fused_prep) {
            e->block_rows(pos_keep, 1);
        }

        e->at_ = pb_guard.saved_at + 2;
        e->r_ = pb_guard.saved_r + dh;
        e->xn_ = pb_guard.saved_xn + e_row;
        e->gr_inj_attn_ = pb_guard.saved_inj_attn + e->hc_;
        e->moe_left_ = false;
        e->moe_left_scale_ = nullptr;
        g_moe_xn_cache = {};
        g_deferred_shared = {};

        if (drw2_fused_prep) {
            herd_q4_drw2_attend_row1(e, il, pos_next);
        } else {
            e->block_attend(pos_next, 1);
        }
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
        e->moe_router(L, 1);
        e->moe_shared(L, il, 1);
        e->tok_ = nullptr;
        const bool defer_step0 = musa_drw2_defer_step0_enabled() && !e->df2_ && !e->opt_.dump;
        g_allow_defer_moe_combine = defer_step0;
        if (!e->moe_card(L, il, 1, false, -1, 0, false)) {
            if (e->moe(L, il, 1)) e->moe_add(1);
        }
        e->layer_tail(L, il, 1);
        g_allow_defer_moe_combine = false;

        // Strict zero-overlap own slot: hn_[5] never aliases hn_[0..4] (guarded by e->rows_ >= 6).
        float* own = e->hn_ + 5u * dh;
        if (defer_step0) {
            e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
            flush_pending_moe_combine();
            (void)cudaMemcpyAsync(own, e->r_, dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
        } else {
            flush_pending_moe_combine();
            (void)cudaMemcpyAsync(own, e->r_, dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
            e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
            flush_pending_moe_combine();
        }

        if (!musa_draft_lmhead_argmax_dispatch(e, out_u4, e->xn_, 1, d_dst0, lds, imma_work_scratch_bytes(lds_b), e->st_, e->output_.scale, dr)) {
            Dev head = e->output_;
            head.n_out = dr;
            e->lin(head, e->xn_, e->logits_, 1, e->xq_);
            e->finish_logits(e->logits_, 1);
            if (!gm::likeliest_rows_musa(e->logits_, dr, 1, d_dst0,
                                         lds, imma_work_scratch_bytes(lds_b), e->st_)) {
                likeliest(e->logits_, dr, d_dst0, e->st_);
            }
        }

        // Restore base row-0 pointers so dev_embed reads at_[2..3] (src_at_row=1) and advances at_[0..1] in place!
        e->at_ = pb_guard.saved_at;
        e->r_ = pb_guard.saved_r;
        e->xn_ = pb_guard.saved_xn;
        e->gr_inj_attn_ = pb_guard.saved_inj_attn;

        sym_pp_exec_draft_step1_in_graph(e, il, pos_step1, dr, /*src_at_row=*/1, own,
                                         out_u4, lds, lds_b, d_dst0, h_dst0);
    });
    return true;
}

// Wave X41-D (DRW2_M2_S1): Merged DRWR(m=2: pos+1, pos+2) + step0(pos+3) single GPU1 MUSA Graph ('DRW6').
// Used when kept_cur == 3 (wlen >= 3) with 1-step draft or fallback.
bool sym_pp_draft_rows2_step0_fused_argmax(Qwen4* e, int32_t tok_keep1, int32_t tok_keep2,
                                           int32_t tok_next, Likeliest* d_dst, Likeliest* h_dst,
                                           int dst_slot, int host_slot,
                                           int split_blocks = 0,
                                           bool need_own = false) {
    static const bool mtp_draft_on = [] {
        const char* v = std::getenv("HERD_MUSA_MTP_DRAFT");
        return !(v && v[0] == '0');
    }();
    if (!mtp_draft_on ||
        !e || !e->all_cached() || !e->opt_.graphs || e->opt_.dump || e->recording_ || e->prompt_scratch_ ||
        !e->block_layer_ || e->basinkv_on() || e->kv_ring() != 0 ||
        !e->hn_ || !e->h_r_ || !e->cur_ || !e->at_ || !e->gr_xn_ || !e->r_ ||
        !e->d_enorm_.p || !e->d_hnorm_.p || !d_dst || !h_dst ||
        e->bell_ || e->card_far_ || e->card_rows() < e->n_used_ ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->layers_.size()) || e->n_layer_ >= int(e->blocks_.size()) ||
        !e->layers_[size_t(e->n_layer_)].moe ||
        gm::imma_lookup_u4_experts(e, e->n_layer_) == nullptr ||
        musa_layer_slots(e, e->n_layer_) == nullptr) {
        return false;
    }

    constexpr int kDraftRowsHrBase = 4;
    constexpr int kDraftRowsMaxM = 4;
    const int step_cap = std::max(1, std::min(e->buf_rows_ / 2, std::max(1, e->rows_ / std::max(1, e->hc_))));
    if (e->rows_ < kDraftRowsHrBase + 2 * kDraftRowsMaxM || step_cap < 3) {
        return false;
    }

    const int64_t pos_keep1 = e->pos_ + 1;
    const int64_t pos_keep2 = e->pos_ + 2;
    const int64_t pos_next = e->pos_ + 3;
    if (pos_next + 1 > e->opt_.max_context) return false;
    if (tok_keep1 < 0 || tok_keep1 >= e->n_vocab_ ||
        tok_keep2 < 0 || tok_keep2 >= e->n_vocab_ ||
        tok_next < 0 || tok_next >= e->n_vocab_) {
        return false;
    }
    if (e->image_at(pos_keep1) || e->image_at(pos_keep2) || e->image_at(pos_next)) {
        return false;
    }

    size_t lds_b = 0;
    void* lds = gm::imma_lookup_decode_scratch(e, &lds_b);
    const auto* out_u4 = gm::imma_lookup_u4_dense(e->output_.p);
    if (!out_u4 || !out_u4->is_u3 || !lds) {
        return false;
    }

    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int at_slot = 2 + (host_slot & 1);
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, 6u);
    if (!h_at) return false;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != e->device_) cudaSetDevice(e->device_);
    struct DevGuard {
        int dev;
        int cur;
        ~DevGuard() {
            if (dev != cur) cudaSetDevice(dev);
        }
    } dg{prev_dev, e->device_};

    e->cover(pos_next + 1);
    if (!e->can_record(1) || pos_next >= e->room(1) || e->rows_ < 6 || e->prompt_lent_ || e->work_lent_) {
        return false;
    }

    const int il = e->n_layer_;
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    const size_t e_row = size_t(e->n_embd_);
    const size_t dh = size_t(e->hc_dim_);
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);

    const size_t hr_row_off = size_t(kDraftRowsHrBase + (host_slot & 1) * kDraftRowsMaxM);
    float* h_r_dst = e->h_r_ + hr_row_off * e_row;
    e->input(tok_keep1, pos_keep1, h_r_dst);
    e->input(tok_keep2, pos_keep2, h_r_dst + e_row);
    e->input(tok_next, pos_next, h_r_dst + 2u * e_row);
    if (cudaMemcpyAsync(e->cur_, h_r_dst, 3u * e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    h_at[0] = pos_keep1;
    h_at[1] = e->turn(pos_keep1);
    h_at[2] = pos_keep2;
    h_at[3] = e->turn(pos_keep2);
    h_at[4] = pos_next;
    h_at[5] = e->turn(pos_next);
    if (cudaMemcpyAsync(e->at_, h_at, 6u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        throw std::runtime_error("DRW2_M2_S1 failed to stage positions");
    }

    const bool save_own = need_own && (e->opt_.window > 2);
    const bool defer_head = (!e->df2_ && !e->opt_.dump && !save_own);
    std::vector<int> wkey;
    wkey.reserve(9);
    wkey.push_back(0x44525736); // 'DRW6' Merged Whole-Draft-Rows(2) + Whole-Draft-Step(0) Graph namespace
    wkey.push_back(e->bound_);
    wkey.push_back(e->head_key(il, 2));
    wkey.push_back(e->head_key(il, 1));
    wkey.push_back(dr);
    wkey.push_back(dst_slot);
    wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);
    wkey.push_back(split_blocks);
    wkey.push_back((save_own ? 1 : 0) | (defer_head ? 2 : 0));

    sym_pp_exec_graph(e, wkey, /*allow_graph=*/true, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        e->whole_rec_ = e->recording_;

        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        g_moe_xn_cache = {};
        g_deferred_shared = {};
        g_allow_defer_moe_combine = false;

        Layer& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];
        auto run_d_proj = [&](int total_s) {
            if (total_s <= e->rows_) {
                e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
            } else {
                const int chunk = std::max(1, std::min({8, 31, e->rows_}));
                for (int s = 0; s < total_s; s += chunk) {
                    const int ms = std::min(chunk, total_s - s);
                    e->lin(e->d_proj_, e->gr_xn_ + size_t(s) * size_t(2 * e->n_embd_),
                           e->r_ + size_t(s) * e_row, ms);
                }
            }
        };

        struct PhaseBShiftGuard {
            Qwen4* q4;
            long long* saved_at;
            float* saved_r;
            float* saved_xn;
            float* saved_inj_attn;
            ~PhaseBShiftGuard() {
                q4->at_ = saved_at;
                q4->r_ = saved_r;
                q4->xn_ = saved_xn;
                q4->gr_inj_attn_ = saved_inj_attn;
            }
        } pb_guard{e, e->at_, e->r_, e->xn_, e->gr_inj_attn_};

        q4_mtp_eh_concat(e->cur_, e->hn_ + dh,
                         static_cast<const float*>(e->d_enorm_.p),
                         static_cast<const float*>(e->d_hnorm_.p),
                         e->gr_xn_, e->n_embd_, e->hc_, 3, e->rms_eps_, e->st_);
        run_d_proj(3 * e->hc_);
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 3);
        e->block_rows(pos_keep1, 2);

        e->at_ = pb_guard.saved_at + 4;
        e->r_ = pb_guard.saved_r + 2u * dh;
        e->xn_ = pb_guard.saved_xn + 2u * e_row;
        e->gr_inj_attn_ = pb_guard.saved_inj_attn + 2 * e->hc_;
        e->moe_left_ = false;
        e->moe_left_scale_ = nullptr;
        g_moe_xn_cache = {};
        g_deferred_shared = {};

        e->block_attend(pos_next, 1);
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
        e->moe_router(L, 1);
        e->moe_shared(L, il, 1);
        e->tok_ = nullptr;
        g_allow_defer_moe_combine = defer_head;
        if (!e->moe_card(L, il, 1, false, -1, 0, false)) {
            if (e->moe(L, il, 1)) e->moe_add(1);
        }
        e->layer_tail(L, il, 1);
        g_allow_defer_moe_combine = false;
        if (save_own) {
            flush_pending_moe_combine();
            (void)cudaMemcpyAsync(e->hn_ + dh, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
        flush_pending_moe_combine();

        bool lm_ok = false;
#if defined(__MUSA_BUILD__)
        if (split_blocks > 0 && !compact_draft_vocab_env_configured()) {
            lm_ok = gm::sym_lmhead_run_gpu1(*out_u4, e->xn_, 1, dr, e->output_.scale, d_dst,
                                            lds, imma_work_scratch_bytes(lds_b), e->st_, split_blocks);
            if (!lm_ok && !e->recording_) {
                gm::sym_lmhead_abort_gpu0_wait(e->st_);
            }
        } else if (split_blocks > 0 && !e->recording_) {
            gm::sym_lmhead_abort_gpu0_wait(e->st_);
        }
#else
        (void)split_blocks;
#endif
        if (!lm_ok && !musa_draft_lmhead_argmax_dispatch(e, out_u4, e->xn_, 1, d_dst, lds, imma_work_scratch_bytes(lds_b), e->st_, e->output_.scale, dr)) {
            Dev head = e->output_;
            head.n_out = dr;
            e->lin(head, e->xn_, e->logits_, 1, e->xq_);
            e->finish_logits(e->logits_, 1);
            if (!gm::likeliest_rows_musa(e->logits_, dr, 1, d_dst,
                                         lds, imma_work_scratch_bytes(lds_b), e->st_)) {
                likeliest(e->logits_, dr, d_dst, e->st_);
            }
        }
        if (cudaMemcpyAsync(h_dst, d_dst, sizeof(*h_dst), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            throw std::runtime_error("DRW2_M2_S1 failed to copy draft pick");
        }
    });
    return true;
}

// Wave X41-D (DRW2_M2): Merged DRWR(m=2: pos+1, pos+2) + step0(pos+3) + dev_embed + step1(pos+4)
// single GPU1 MUSA Graph ('DRW5', 0x44525735; isolated from DRW3=0x44525733 and DRW4=0x44525734).
bool sym_pp_draft_rows2_2step_dev_embed_argmax(Qwen4* e, int32_t tok_keep1, int32_t tok_keep2,
                                               int32_t tok_next, Likeliest* d_dst0, Likeliest* h_dst0,
                                               int dst0_slot, int host_slot) {
    static const bool mtp_draft_on = [] {
        const char* v = std::getenv("HERD_MUSA_MTP_DRAFT");
        return !(v && v[0] == '0');
    }();
    if (!musa_drft2_dev_embed_enabled() ||        !mtp_draft_on || !e || !e->all_cached() || !e->opt_.graphs || e->opt_.dump ||
        e->recording_ || e->prompt_scratch_ || !e->block_layer_ || e->basinkv_on() || e->kv_ring() != 0 ||
        !e->hn_ || !e->h_r_ || !e->cur_ || !e->at_ || !e->gr_xn_ || !e->r_ ||
        !e->d_enorm_.p || !e->d_hnorm_.p || !d_dst0 || !h_dst0 ||
        e->bell_ || e->card_far_ || e->card_rows() < e->n_used_ ||
        e->rows_ < 6 || e->opt_.window < 3 ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->layers_.size()) || e->n_layer_ >= int(e->blocks_.size()) ||
        !e->layers_[size_t(e->n_layer_)].moe ||
        gm::imma_lookup_u4_experts(e, e->n_layer_) == nullptr ||
        musa_layer_slots(e, e->n_layer_) == nullptr) {
        return false;
    }

    constexpr int kDraftRowsHrBase = 4;
    constexpr int kDraftRowsMaxM = 4;
    const int step_cap = std::max(1, std::min(e->buf_rows_ / 2, std::max(1, e->rows_ / std::max(1, e->hc_))));
    if (e->rows_ < kDraftRowsHrBase + 2 * kDraftRowsMaxM || step_cap < 3) return false;

    const int64_t pos_keep1 = e->pos_ + 1;
    const int64_t pos_keep2 = e->pos_ + 2;
    const int64_t pos_next = e->pos_ + 3;
    const int64_t pos_step1 = pos_next + 1;
    if (pos_step1 + 1 > e->opt_.max_context) return false;
    if (tok_keep1 < 0 || tok_keep1 >= e->n_vocab_ ||
        tok_keep2 < 0 || tok_keep2 >= e->n_vocab_ ||
        tok_next < 0 || tok_next >= e->n_vocab_) {
        return false;
    }
    if (e->image_at(pos_keep1) || e->image_at(pos_keep2) || e->image_at(pos_next) || e->image_at(pos_step1)) {
        return false;
    }
    int64_t turns_first = 0;
    if (e->turns(pos_keep1, 4, &turns_first) != nullptr) return false;
    if (e->turn(pos_step1) != e->turn(pos_next) + 1) return false;

    size_t lds_b = 0;
    void* lds = gm::imma_lookup_decode_scratch(e, &lds_b);
    const auto* out_u4 = gm::imma_lookup_u4_dense(e->output_.p);
    if (!out_u4 || !out_u4->is_u3 || !lds) return false;

    const int il = e->n_layer_;
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    if (!gm::sym_pp_dev_embed_ensure(e->device_, e->tok_embd_, e->tok_type_, e->tok_row_, dr, e->n_embd_)) {
        return false;
    }

    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int at_slot = 2 + (host_slot & 1);
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, 6u);
    if (!h_at) return false;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != e->device_) cudaSetDevice(e->device_);
    struct DevGuard {
        int dev;
        int cur;
        ~DevGuard() {
            if (dev != cur) cudaSetDevice(dev);
        }
    } dg{prev_dev, e->device_};

    e->cover(pos_next + 2);
    if (!e->can_record(1) || pos_step1 >= e->room(1) || e->prompt_lent_ || e->work_lent_) return false;

    const size_t e_row = size_t(e->n_embd_);
    const size_t dh = size_t(e->hc_dim_);
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);

    const size_t hr_row_off = size_t(kDraftRowsHrBase + (host_slot & 1) * kDraftRowsMaxM);
    float* h_r_dst = e->h_r_ + hr_row_off * e_row;
    e->input(tok_keep1, pos_keep1, h_r_dst);
    e->input(tok_keep2, pos_keep2, h_r_dst + e_row);
    e->input(tok_next, pos_next, h_r_dst + 2u * e_row);
    if (cudaMemcpyAsync(e->cur_, h_r_dst, 3u * e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    h_at[0] = pos_keep1;
    h_at[1] = e->turn(pos_keep1);
    h_at[2] = pos_keep2;
    h_at[3] = e->turn(pos_keep2);
    h_at[4] = pos_next;
    h_at[5] = e->turn(pos_next);
    if (cudaMemcpyAsync(e->at_, h_at, 6u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        throw std::runtime_error("DRW2_M2 failed to stage positions");
    }

    std::vector<int> wkey;
    wkey.reserve(8);
    wkey.push_back(0x44525735); // 'DRW5' Merged DRWR(m=2) + step0 + dev_embed + step1 single Graph
    wkey.push_back(e->bound_);
    wkey.push_back(e->head_key(il, 1));
    wkey.push_back(e->head_key(il, 2));
    wkey.push_back(dr);
    wkey.push_back(dst0_slot);
    wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);
    wkey.push_back(e->df2_ ? 1 : 0);

    sym_pp_exec_graph(e, wkey, /*allow_graph=*/true, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        e->whole_rec_ = e->recording_;

        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        g_moe_xn_cache = {};
        g_deferred_shared = {};
        g_allow_defer_moe_combine = false;

        Layer& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];
        auto run_d_proj = [&](int total_s) {
            if (total_s <= e->rows_) {
                e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
            } else {
                const int chunk = std::max(1, std::min({8, 31, e->rows_}));
                for (int s = 0; s < total_s; s += chunk) {
                    const int ms = std::min(chunk, total_s - s);
                    e->lin(e->d_proj_, e->gr_xn_ + size_t(s) * size_t(2 * e->n_embd_),
                           e->r_ + size_t(s) * e_row, ms);
                }
            }
        };

        struct PhaseBShiftGuard {
            Qwen4* q4;
            long long* saved_at;
            float* saved_r;
            float* saved_xn;
            float* saved_inj_attn;
            ~PhaseBShiftGuard() {
                q4->at_ = saved_at;
                q4->r_ = saved_r;
                q4->xn_ = saved_xn;
                q4->gr_inj_attn_ = saved_inj_attn;
            }
        } pb_guard{e, e->at_, e->r_, e->xn_, e->gr_inj_attn_};

        q4_mtp_eh_concat(e->cur_, e->hn_ + dh,
                         static_cast<const float*>(e->d_enorm_.p),
                         static_cast<const float*>(e->d_hnorm_.p),
                         e->gr_xn_, e->n_embd_, e->hc_, 3, e->rms_eps_, e->st_);
        run_d_proj(3 * e->hc_);
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 3);
        const bool drw5_opt_on = musa_drw2_defer_step0_enabled();
        bool drw2_fused_prep = false;
        if (drw5_opt_on && herd_q4_drw2_prep_pair && herd_q4_drw2_attend_row1) {
            e->block_rows(pos_keep1, 1);
            e->at_ = pb_guard.saved_at + 2;
            e->r_ = pb_guard.saved_r + dh;
            e->xn_ = pb_guard.saved_xn + e_row;
            e->gr_inj_attn_ = pb_guard.saved_inj_attn + e->hc_;
            drw2_fused_prep = herd_q4_drw2_prep_pair(e, il, pos_keep2);
            if (!drw2_fused_prep) {
                e->block_rows(pos_keep2, 1);
            }
        } else {
            e->block_rows(pos_keep1, 2);
        }

        e->at_ = pb_guard.saved_at + 4;
        e->r_ = pb_guard.saved_r + 2u * dh;
        e->xn_ = pb_guard.saved_xn + 2u * e_row;
        e->gr_inj_attn_ = pb_guard.saved_inj_attn + 2 * e->hc_;
        e->moe_left_ = false;
        e->moe_left_scale_ = nullptr;
        g_moe_xn_cache = {};
        g_deferred_shared = {};

        if (drw2_fused_prep) {
            herd_q4_drw2_attend_row1(e, il, pos_next);
        } else {
            e->block_attend(pos_next, 1);
        }
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
        e->moe_router(L, 1);
        e->moe_shared(L, il, 1);
        e->tok_ = nullptr;
        const bool defer_step0 = drw5_opt_on && !e->df2_ && !e->opt_.dump;
        g_allow_defer_moe_combine = defer_step0;
        if (!e->moe_card(L, il, 1, false, -1, 0, false)) {
            if (e->moe(L, il, 1)) e->moe_add(1);
        }
        e->layer_tail(L, il, 1);
        g_allow_defer_moe_combine = false;

        // Strict zero-overlap own slot: hn_[5] never aliases hn_[0..4] (guarded by e->rows_ >= 6).
        float* own = e->hn_ + 5u * dh;
        if (defer_step0) {
            e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
            flush_pending_moe_combine();
            (void)cudaMemcpyAsync(own, e->r_, dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
        } else {
            flush_pending_moe_combine();
            (void)cudaMemcpyAsync(own, e->r_, dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
            e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
            flush_pending_moe_combine();
        }

        if (!musa_draft_lmhead_argmax_dispatch(e, out_u4, e->xn_, 1, d_dst0, lds, imma_work_scratch_bytes(lds_b), e->st_, e->output_.scale, dr)) {
            Dev head = e->output_;
            head.n_out = dr;
            e->lin(head, e->xn_, e->logits_, 1, e->xq_);
            e->finish_logits(e->logits_, 1);
            if (!gm::likeliest_rows_musa(e->logits_, dr, 1, d_dst0,
                                         lds, imma_work_scratch_bytes(lds_b), e->st_)) {
                likeliest(e->logits_, dr, d_dst0, e->st_);
            }
        }

        // Restore base row-0 pointers so dev_embed reads at_[4..5] (src_at_row=2) and advances at_[0..1] in place!
        e->at_ = pb_guard.saved_at;
        e->r_ = pb_guard.saved_r;
        e->xn_ = pb_guard.saved_xn;
        e->gr_inj_attn_ = pb_guard.saved_inj_attn;

        sym_pp_exec_draft_step1_in_graph(e, il, pos_step1, dr, /*src_at_row=*/2, own,
                                         out_u4, lds, lds_b, d_dst0, h_dst0);
    });
    return true;
}

// Wave X63-D2 (DRW2_M3): Merged DRWR(m=3: pos+1, pos+2, pos+3) + step0(pos+4) + dev_embed + step1(pos+5)
// single GPU1 MUSA Graph ('DRW7', 0x44525737; isolated from DRW2..DRW6).
bool sym_pp_draft_rows3_2step_dev_embed_argmax(Qwen4* e, int32_t tok_keep1, int32_t tok_keep2,
                                               int32_t tok_keep3, int32_t tok_next,
                                               Likeliest* d_dst0, Likeliest* h_dst0,
                                               int dst0_slot, int host_slot) {
    static const bool mtp_draft_on = [] {
        const char* v = std::getenv("HERD_MUSA_MTP_DRAFT");
        return !(v && v[0] == '0');
    }();
    if (!musa_drft2_dev_embed_enabled() ||        !mtp_draft_on || !e || !e->all_cached() || !e->opt_.graphs || e->opt_.dump ||
        e->recording_ || e->prompt_scratch_ || !e->block_layer_ || e->basinkv_on() || e->kv_ring() != 0 ||
        !e->hn_ || !e->h_r_ || !e->cur_ || !e->at_ || !e->gr_xn_ || !e->r_ ||
        !e->d_enorm_.p || !e->d_hnorm_.p || !d_dst0 || !h_dst0 ||
        e->bell_ || e->card_far_ || e->card_rows() < e->n_used_ ||
        e->rows_ < 6 || e->opt_.window < 3 ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->layers_.size()) || e->n_layer_ >= int(e->blocks_.size()) ||
        !e->layers_[size_t(e->n_layer_)].moe ||
        gm::imma_lookup_u4_experts(e, e->n_layer_) == nullptr ||
        musa_layer_slots(e, e->n_layer_) == nullptr) {
        return false;
    }

    constexpr int kDraftRowsHrBase = 4;
    constexpr int kDraftRowsMaxM = 4;
    const int step_cap = std::max(1, std::min(e->buf_rows_ / 2, std::max(1, e->rows_ / std::max(1, e->hc_))));
    if (e->rows_ < kDraftRowsHrBase + 2 * kDraftRowsMaxM || step_cap < 4) return false;

    const int64_t pos_keep1 = e->pos_ + 1;
    const int64_t pos_keep2 = e->pos_ + 2;
    const int64_t pos_keep3 = e->pos_ + 3;
    const int64_t pos_next = e->pos_ + 4;
    const int64_t pos_step1 = pos_next + 1;
    if (pos_step1 + 1 > e->opt_.max_context) return false;
    if (tok_keep1 < 0 || tok_keep1 >= e->n_vocab_ ||
        tok_keep2 < 0 || tok_keep2 >= e->n_vocab_ ||
        tok_keep3 < 0 || tok_keep3 >= e->n_vocab_ ||
        tok_next < 0 || tok_next >= e->n_vocab_) {
        return false;
    }
    if (e->image_at(pos_keep1) || e->image_at(pos_keep2) || e->image_at(pos_keep3) ||
        e->image_at(pos_next) || e->image_at(pos_step1)) {
        return false;
    }
    int64_t turns_first = 0;
    if (e->turns(pos_keep1, 5, &turns_first) != nullptr) return false;
    if (e->turn(pos_step1) != e->turn(pos_next) + 1) return false;

    size_t lds_b = 0;
    void* lds = gm::imma_lookup_decode_scratch(e, &lds_b);
    const auto* out_u4 = gm::imma_lookup_u4_dense(e->output_.p);
    if (!out_u4 || !out_u4->is_u3 || !lds) return false;

    const int il = e->n_layer_;
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    if (!gm::sym_pp_dev_embed_ensure(e->device_, e->tok_embd_, e->tok_type_, e->tok_row_, dr, e->n_embd_)) {
        return false;
    }

    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int at_slot = 2 + (host_slot & 1);
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, 8u);
    if (!h_at) return false;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != e->device_) cudaSetDevice(e->device_);
    struct DevGuard {
        int dev;
        int cur;
        ~DevGuard() {
            if (dev != cur) cudaSetDevice(dev);
        }
    } dg{prev_dev, e->device_};

    e->cover(pos_next + 2);
    if (!e->can_record(1) || pos_step1 >= e->room(1) || e->prompt_lent_ || e->work_lent_) return false;

    const size_t e_row = size_t(e->n_embd_);
    const size_t dh = size_t(e->hc_dim_);
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);

    const size_t hr_row_off = size_t(kDraftRowsHrBase + (host_slot & 1) * kDraftRowsMaxM);
    float* h_r_dst = e->h_r_ + hr_row_off * e_row;
    e->input(tok_keep1, pos_keep1, h_r_dst);
    e->input(tok_keep2, pos_keep2, h_r_dst + e_row);
    e->input(tok_keep3, pos_keep3, h_r_dst + 2u * e_row);
    e->input(tok_next, pos_next, h_r_dst + 3u * e_row);
    if (cudaMemcpyAsync(e->cur_, h_r_dst, 4u * e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    h_at[0] = pos_keep1;
    h_at[1] = e->turn(pos_keep1);
    h_at[2] = pos_keep2;
    h_at[3] = e->turn(pos_keep2);
    h_at[4] = pos_keep3;
    h_at[5] = e->turn(pos_keep3);
    h_at[6] = pos_next;
    h_at[7] = e->turn(pos_next);
    if (cudaMemcpyAsync(e->at_, h_at, 8u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        throw std::runtime_error("DRW2_M3 failed to stage positions");
    }

    std::vector<int> wkey;
    wkey.reserve(8);
    wkey.push_back(0x44525737); // 'DRW7' Merged DRWR(m=3) + step0 + dev_embed + step1 single Graph
    wkey.push_back(e->bound_);
    wkey.push_back(e->head_key(il, 1));
    wkey.push_back(e->head_key(il, 3));
    wkey.push_back(dr);
    wkey.push_back(dst0_slot);
    wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);
    wkey.push_back(e->df2_ ? 1 : 0);

    sym_pp_exec_graph(e, wkey, /*allow_graph=*/true, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        e->whole_rec_ = e->recording_;

        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        g_moe_xn_cache = {};
        g_deferred_shared = {};
        g_allow_defer_moe_combine = false;

        Layer& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];
        auto run_d_proj = [&](int total_s) {
            if (total_s <= e->rows_) {
                e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
            } else {
                const int chunk = std::max(1, std::min({8, 31, e->rows_}));
                for (int s = 0; s < total_s; s += chunk) {
                    const int ms = std::min(chunk, total_s - s);
                    e->lin(e->d_proj_, e->gr_xn_ + size_t(s) * size_t(2 * e->n_embd_),
                           e->r_ + size_t(s) * e_row, ms);
                }
            }
        };

        struct PhaseBShiftGuard {
            Qwen4* q4;
            long long* saved_at;
            float* saved_r;
            float* saved_xn;
            float* saved_inj_attn;
            ~PhaseBShiftGuard() {
                q4->at_ = saved_at;
                q4->r_ = saved_r;
                q4->xn_ = saved_xn;
                q4->gr_inj_attn_ = saved_inj_attn;
            }
        } pb_guard{e, e->at_, e->r_, e->xn_, e->gr_inj_attn_};

        q4_mtp_eh_concat(e->cur_, e->hn_ + dh,
                         static_cast<const float*>(e->d_enorm_.p),
                         static_cast<const float*>(e->d_hnorm_.p),
                         e->gr_xn_, e->n_embd_, e->hc_, 4, e->rms_eps_, e->st_);
        run_d_proj(4 * e->hc_);
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 4);
        e->block_rows(pos_keep1, 3);

        e->at_ = pb_guard.saved_at + 6;
        e->r_ = pb_guard.saved_r + 3u * dh;
        e->xn_ = pb_guard.saved_xn + 3u * e_row;
        e->gr_inj_attn_ = pb_guard.saved_inj_attn + 3 * e->hc_;
        e->moe_left_ = false;
        e->moe_left_scale_ = nullptr;
        g_moe_xn_cache = {};
        g_deferred_shared = {};

        e->block_attend(pos_next, 1);
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
        e->moe_router(L, 1);
        e->moe_shared(L, il, 1);
        e->tok_ = nullptr;
        g_allow_defer_moe_combine = false;
        if (!e->moe_card(L, il, 1, false, -1, 0, false)) {
            if (e->moe(L, il, 1)) e->moe_add(1);
        }
        e->layer_tail(L, il, 1);
        flush_pending_moe_combine();

        // Strict zero-overlap own slot: hn_[5] never aliases hn_[0..4] (guarded by e->rows_ >= 6).
        float* own = e->hn_ + 5u * dh;
        (void)cudaMemcpyAsync(own, e->r_, dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
        flush_pending_moe_combine();

        if (!musa_draft_lmhead_argmax_dispatch(e, out_u4, e->xn_, 1, d_dst0, lds, imma_work_scratch_bytes(lds_b), e->st_, e->output_.scale, dr)) {
            Dev head = e->output_;
            head.n_out = dr;
            e->lin(head, e->xn_, e->logits_, 1, e->xq_);
            e->finish_logits(e->logits_, 1);
            if (!gm::likeliest_rows_musa(e->logits_, dr, 1, d_dst0,
                                         lds, imma_work_scratch_bytes(lds_b), e->st_)) {
                likeliest(e->logits_, dr, d_dst0, e->st_);
            }
        }

        // Restore base row-0 pointers so dev_embed reads at_[6..7] (src_at_row=3) and advances at_[0..1] in place!
        e->at_ = pb_guard.saved_at;
        e->r_ = pb_guard.saved_r;
        e->xn_ = pb_guard.saved_xn;
        e->gr_inj_attn_ = pb_guard.saved_inj_attn;

        sym_pp_exec_draft_step1_in_graph(e, il, pos_step1, dr, /*src_at_row=*/3, own,
                                         out_u4, lds, lds_b, d_dst0, h_dst0);
    });
    return true;
}

// Wave X13-A (DRFT3): Zero-host-sync 3-step single MUSA Graph (step0 -> step1 -> step2 -> 24 B D2H).
// Preserves critical invariant: ONLY step0 corresponds to hn_[0] at pos0; own=hn_[5] is overwritten in-place for step1->step2.
bool sym_pp_draft_3step_dev_embed_argmax(Qwen4* e, int32_t tok0,
                                         Likeliest* d_dst0, Likeliest* h_dst0,
                                         int dst0_slot, int host_slot) {
    static const bool mtp_draft_on = [] {
        const char* v = std::getenv("HERD_MUSA_MTP_DRAFT");
        return !(v && v[0] == '0');
    }();
    if (!musa_drft2_dev_embed_enabled() || !mtp_draft_on ||
        !e || !e->all_cached() || !e->opt_.graphs || e->opt_.dump || e->recording_ || e->prompt_scratch_ ||
        !e->block_layer_ || e->basinkv_on() || e->kv_ring() != 0 ||
        !e->hn_ || !e->h_r_ || !e->cur_ || !e->at_ || !e->gr_xn_ || !e->r_ ||
        !e->d_enorm_.p || !e->d_hnorm_.p || !d_dst0 || !h_dst0 ||
        e->bell_ || e->card_far_ || e->card_rows() < e->n_used_ ||
        e->rows_ < 6 || e->opt_.window < 4 ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->layers_.size()) || e->n_layer_ >= int(e->blocks_.size()) ||
        !e->layers_[size_t(e->n_layer_)].moe ||
        gm::imma_lookup_u4_experts(e, e->n_layer_) == nullptr ||
        musa_layer_slots(e, e->n_layer_) == nullptr) {
        return false;
    }

    const int64_t pos0 = e->pos_;
    const int64_t pos1 = pos0 + 1;
    const int64_t pos2 = pos0 + 2;
    if (pos1 + 1 > e->opt_.max_context || pos2 + 1 > e->opt_.max_context || tok0 < 0 || tok0 >= e->n_vocab_) return false;
    if (e->image_at(pos0) || e->image_at(pos1) || e->image_at(pos2)) return false;
    int64_t turns_first = 0;
    if (e->turns(pos0, 3, &turns_first) != nullptr) return false;
    if (e->turn(pos1) != e->turn(pos0) + 1 || e->turn(pos2) != e->turn(pos1) + 1) return false;

    size_t lds_b = 0;
    void* lds = gm::imma_lookup_decode_scratch(e, &lds_b);
    const auto* out_u4 = gm::imma_lookup_u4_dense(e->output_.p);
    if (!out_u4 || !out_u4->is_u3 || !lds) return false;

    const int il = e->n_layer_;
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    if (!sym_pp_ensure_b2_hybrid_tok_table(e, dr)) {
        return false;
    }

    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int at_slot = (host_slot >= 0) ? (host_slot & 1) : 0;
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, 2u);
    if (!h_at) return false;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != e->device_) cudaSetDevice(e->device_);
    struct DevGuard {
        int dev;
        int cur;
        ~DevGuard() {
            if (dev != cur) cudaSetDevice(dev);
        }
    } dg{prev_dev, e->device_};

    e->cover(pos2 + 1);
    if (!e->can_record(1) || pos1 >= e->room(1) || pos2 >= e->room(1) || e->prompt_lent_ || e->work_lent_) return false;

    const size_t e_row = size_t(e->n_embd_);
    const size_t dh = size_t(e->hc_dim_);
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);

    const int hr_slot = (host_slot >= 0 && host_slot < 2) ? (2 + host_slot) : 2;
    float* h_r_ptr = e->h_r_ + size_t(hr_slot) * e_row;
    gm::sym_pp_wait_h2d_done(dev_idx, at_slot);
    e->input(tok0, pos0, h_r_ptr);
    if (cudaMemcpyAsync(e->cur_, h_r_ptr, e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    h_at[0] = pos0;
    h_at[1] = e->turn(pos0);
    if (cudaMemcpyAsync(e->at_, h_at, 2u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    gm::sym_pp_mark_h2d_done(dev_idx, at_slot, e->st_);

    std::vector<int> wkey;
    wkey.reserve(8);
    wkey.push_back(0x44524633); // 'DRF3' Zero-Host-Sync 3-Step Whole-Draft Graph
    wkey.push_back(e->bound_);
    wkey.push_back(e->head_key(il, 1));
    wkey.push_back(e->head_key(il, 2));
    wkey.push_back(dr);
    wkey.push_back(dst0_slot);
    wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);
    wkey.push_back(e->df2_ ? 1 : 0);

    sym_pp_exec_graph(e, wkey, /*allow_graph=*/true, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        e->whole_rec_ = e->recording_;

        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        g_moe_xn_cache = {};
        g_deferred_shared = {};
        g_allow_defer_moe_combine = false;

        Layer& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];
        float* own = e->hn_ + 5u * dh; // strict zero-overlap with hn_[0..4] (guarded by e->rows_ >= 6)

        q4_mtp_eh_concat(e->cur_, e->hn_,
                         static_cast<const float*>(e->d_enorm_.p),
                         static_cast<const float*>(e->d_hnorm_.p),
                         e->gr_xn_, e->n_embd_, e->hc_, 1, e->rms_eps_, e->st_);
        const int total_s = e->hc_;
        if (total_s <= e->rows_) {
            e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
        } else {
            const int chunk = std::max(1, std::min({8, 31, e->rows_}));
            for (int s = 0; s < total_s; s += chunk) {
                const int ms = std::min(chunk, total_s - s);
                e->lin(e->d_proj_, e->gr_xn_ + size_t(s) * size_t(2 * e->n_embd_),
                       e->r_ + size_t(s) * e_row, ms);
            }
        }
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 1);
        e->block_attend(pos0, 1);
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
        e->moe_router(L, 1);
        e->moe_shared(L, il, 1);
        e->tok_ = nullptr;
        g_allow_defer_moe_combine = false;
        if (!e->moe_card(L, il, 1, false, -1, 0, false)) {
            if (e->moe(L, il, 1)) e->moe_add(1);
        }
        e->layer_tail(L, il, 1);
        flush_pending_moe_combine();
        (void)cudaMemcpyAsync(own, e->r_, dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
        flush_pending_moe_combine();

        if (!musa_draft_lmhead_argmax_dispatch(e, out_u4, e->xn_, 1, d_dst0, lds, imma_work_scratch_bytes(lds_b), e->st_, e->output_.scale, dr)) {
            Dev head = e->output_;
            head.n_out = dr;
            e->lin(head, e->xn_, e->logits_, 1, e->xq_);
            e->finish_logits(e->logits_, 1);
            if (!gm::likeliest_rows_musa(e->logits_, dr, 1, d_dst0,
                                         lds, imma_work_scratch_bytes(lds_b), e->st_)) {
                likeliest(e->logits_, dr, d_dst0, e->st_);
            }
        }

        // Chain step1 (save_own_out=true) -> step2 (save_own_out=false), then ONE 24 B D2H copy.
        sym_pp_exec_b2_hybrid_step_in_graph(e, il, pos1, dr, /*src_at_row=*/0, own,
                                            out_u4, lds, lds_b, d_dst0, d_dst0 + 1, /*save_own_out=*/true);
        sym_pp_exec_b2_hybrid_step_in_graph(e, il, pos2, dr, /*src_at_row=*/0, own,
                                            out_u4, lds, lds_b, d_dst0 + 1, d_dst0 + 2, /*save_own_out=*/false);
        if (cudaMemcpyAsync(h_dst0, d_dst0, 3u * sizeof(*h_dst0), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            throw std::runtime_error("DRFT3 failed to copy 24 B draft picks");
        }
    });
    return true;
}

// Wave X13-A (DRW2S3): Merged DRWR(m=1) + step0 + step1 + step2 single GPU1 Graph (24 B D2H).
bool sym_pp_draft_rows1_3step_dev_embed_argmax(Qwen4* e, int32_t tok_keep, int32_t tok_next,
                                               Likeliest* d_dst0, Likeliest* h_dst0,
                                               int dst0_slot, int host_slot) {
    static const bool mtp_draft_on = [] {
        const char* v = std::getenv("HERD_MUSA_MTP_DRAFT");
        return !(v && v[0] == '0');
    }();
    if (!musa_drft2_dev_embed_enabled() ||        !mtp_draft_on || !e || !e->all_cached() || !e->opt_.graphs || e->opt_.dump ||
        e->recording_ || e->prompt_scratch_ || !e->block_layer_ || e->basinkv_on() || e->kv_ring() != 0 ||
        !e->hn_ || !e->h_r_ || !e->cur_ || !e->at_ || !e->gr_xn_ || !e->r_ ||
        !e->d_enorm_.p || !e->d_hnorm_.p || !d_dst0 || !h_dst0 ||
        e->bell_ || e->card_far_ || e->card_rows() < e->n_used_ ||
        e->rows_ < 6 || e->opt_.window < 4 ||
        e->n_layer_ < 0 || e->n_layer_ >= int(e->layers_.size()) || e->n_layer_ >= int(e->blocks_.size()) ||
        !e->layers_[size_t(e->n_layer_)].moe ||
        gm::imma_lookup_u4_experts(e, e->n_layer_) == nullptr ||
        musa_layer_slots(e, e->n_layer_) == nullptr) {
        return false;
    }

    constexpr int kDraftRowsHrBase = 4;
    constexpr int kDraftRowsMaxM = 4;
    const int step_cap = std::max(1, std::min(e->buf_rows_ / 2, std::max(1, e->rows_ / std::max(1, e->hc_))));
    if (e->rows_ < kDraftRowsHrBase + 2 * kDraftRowsMaxM || step_cap < 2) return false;

    const int64_t pos_keep = e->pos_ + 1;
    const int64_t pos_next = e->pos_ + 2;
    const int64_t pos_step1 = e->pos_ + 3;
    const int64_t pos_step2 = e->pos_ + 4;
    if (pos_step1 + 1 > e->opt_.max_context || pos_step2 + 1 > e->opt_.max_context) return false;
    if (tok_keep < 0 || tok_keep >= e->n_vocab_ || tok_next < 0 || tok_next >= e->n_vocab_) return false;
    if (e->image_at(pos_keep) || e->image_at(pos_next) || e->image_at(pos_step1) || e->image_at(pos_step2)) return false;
    int64_t turns_first = 0;
    if (e->turns(pos_keep, 4, &turns_first) != nullptr) return false;
    if (e->turn(pos_step1) != e->turn(pos_next) + 1 || e->turn(pos_step2) != e->turn(pos_step1) + 1) return false;

    size_t lds_b = 0;
    void* lds = gm::imma_lookup_decode_scratch(e, &lds_b);
    const auto* out_u4 = gm::imma_lookup_u4_dense(e->output_.p);
    if (!out_u4 || !out_u4->is_u3 || !lds) return false;

    const int il = e->n_layer_;
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    if (!sym_pp_ensure_b2_hybrid_tok_table(e, dr)) {
        return false;
    }

    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int at_slot = 2 + (host_slot & 1);
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, 4u);
    if (!h_at) return false;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != e->device_) cudaSetDevice(e->device_);
    struct DevGuard {
        int dev;
        int cur;
        ~DevGuard() {
            if (dev != cur) cudaSetDevice(dev);
        }
    } dg{prev_dev, e->device_};

    e->cover(pos_step2 + 1);
    if (!e->can_record(1) || pos_step1 >= e->room(1) || pos_step2 >= e->room(1) || e->prompt_lent_ || e->work_lent_) return false;

    const size_t e_row = size_t(e->n_embd_);
    const size_t dh = size_t(e->hc_dim_);
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);

    const size_t hr_row_off = size_t(kDraftRowsHrBase + (host_slot & 1) * kDraftRowsMaxM);
    float* h_r_dst = e->h_r_ + hr_row_off * e_row;
    e->input(tok_keep, pos_keep, h_r_dst);
    e->input(tok_next, pos_next, h_r_dst + e_row);
    if (cudaMemcpyAsync(e->cur_, h_r_dst, 2u * e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    h_at[0] = pos_keep;
    h_at[1] = e->turn(pos_keep);
    h_at[2] = pos_next;
    h_at[3] = e->turn(pos_next);
    if (cudaMemcpyAsync(e->at_, h_at, 4u * sizeof(long long), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        throw std::runtime_error("DRW2S3 failed to stage positions");
    }

    std::vector<int> wkey;
    wkey.reserve(8);
    wkey.push_back(0x44525734); // 'DRW4' Merged DRW2 + step1 + step2 single Graph
    wkey.push_back(e->bound_);
    wkey.push_back(e->head_key(il, 1));
    wkey.push_back(e->head_key(il, 2));
    wkey.push_back(dr);
    wkey.push_back(dst0_slot);
    wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);
    wkey.push_back(e->df2_ ? 1 : 0);

    sym_pp_exec_graph(e, wkey, /*allow_graph=*/true, [&] {
        struct WholeRecGuard {
            bool& on;
            bool prev;
            ~WholeRecGuard() { on = prev; }
        } wrg{e->whole_rec_, e->whole_rec_};
        e->whole_rec_ = e->recording_;

        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        g_moe_xn_cache = {};
        g_deferred_shared = {};
        g_allow_defer_moe_combine = false;

        Layer& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];
        auto run_d_proj = [&](int total_s) {
            if (total_s <= e->rows_) {
                e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
            } else {
                const int chunk = std::max(1, std::min({8, 31, e->rows_}));
                for (int s = 0; s < total_s; s += chunk) {
                    const int ms = std::min(chunk, total_s - s);
                    e->lin(e->d_proj_, e->gr_xn_ + size_t(s) * size_t(2 * e->n_embd_),
                           e->r_ + size_t(s) * e_row, ms);
                }
            }
        };

        struct PhaseBShiftGuard {
            Qwen4* q4;
            long long* saved_at;
            float* saved_r;
            float* saved_xn;
            float* saved_inj_attn;
            ~PhaseBShiftGuard() {
                q4->at_ = saved_at;
                q4->r_ = saved_r;
                q4->xn_ = saved_xn;
                q4->gr_inj_attn_ = saved_inj_attn;
            }
        } pb_guard{e, e->at_, e->r_, e->xn_, e->gr_inj_attn_};

        q4_mtp_eh_concat(e->cur_, e->hn_ + dh,
                         static_cast<const float*>(e->d_enorm_.p),
                         static_cast<const float*>(e->d_hnorm_.p),
                         e->gr_xn_, e->n_embd_, e->hc_, 2, e->rms_eps_, e->st_);
        run_d_proj(2 * e->hc_);
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 2);
        const bool drw2_fused_prep =
            herd_q4_drw2_prep_pair && herd_q4_drw2_attend_row1 &&
            herd_q4_drw2_prep_pair(e, il, pos_keep);
        if (!drw2_fused_prep) {
            e->block_rows(pos_keep, 1);
        }

        e->at_ = pb_guard.saved_at + 2;
        e->r_ = pb_guard.saved_r + dh;
        e->xn_ = pb_guard.saved_xn + e_row;
        e->gr_inj_attn_ = pb_guard.saved_inj_attn + e->hc_;
        e->moe_left_ = false;
        e->moe_left_scale_ = nullptr;
        g_moe_xn_cache = {};
        g_deferred_shared = {};

        if (drw2_fused_prep) {
            herd_q4_drw2_attend_row1(e, il, pos_next);
        } else {
            e->block_attend(pos_next, 1);
        }
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
        e->moe_router(L, 1);
        e->moe_shared(L, il, 1);
        e->tok_ = nullptr;
        g_allow_defer_moe_combine = false;
        if (!e->moe_card(L, il, 1, false, -1, 0, false)) {
            if (e->moe(L, il, 1)) e->moe_add(1);
        }
        e->layer_tail(L, il, 1);
        flush_pending_moe_combine();

        float* own = e->hn_ + 5u * dh;
        (void)cudaMemcpyAsync(own, e->r_, dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
        flush_pending_moe_combine();

        if (!musa_draft_lmhead_argmax_dispatch(e, out_u4, e->xn_, 1, d_dst0, lds, imma_work_scratch_bytes(lds_b), e->st_, e->output_.scale, dr)) {
            Dev head = e->output_;
            head.n_out = dr;
            e->lin(head, e->xn_, e->logits_, 1, e->xq_);
            e->finish_logits(e->logits_, 1);
            if (!gm::likeliest_rows_musa(e->logits_, dr, 1, d_dst0,
                                         lds, imma_work_scratch_bytes(lds_b), e->st_)) {
                likeliest(e->logits_, dr, d_dst0, e->st_);
            }
        }

        // Restore base row-0 pointers so step1 reads at_[2..3] (src_at_row=1) -> at_[0..1],
        // and step2 reads at_[0..1] (src_at_row=0) -> at_[0..1], finishing with ONE 24 B D2H!
        e->at_ = pb_guard.saved_at;
        e->r_ = pb_guard.saved_r;
        e->xn_ = pb_guard.saved_xn;
        e->gr_inj_attn_ = pb_guard.saved_inj_attn;

        sym_pp_exec_b2_hybrid_step_in_graph(e, il, pos_step1, dr, /*src_at_row=*/1, own,
                                            out_u4, lds, lds_b, d_dst0, d_dst0 + 1, /*save_own_out=*/true);
        sym_pp_exec_b2_hybrid_step_in_graph(e, il, pos_step2, dr, /*src_at_row=*/0, own,
                                            out_u4, lds, lds_b, d_dst0 + 1, d_dst0 + 2, /*save_own_out=*/false);
        if (cudaMemcpyAsync(h_dst0, d_dst0, 3u * sizeof(*h_dst0), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            throw std::runtime_error("DRW2S3 failed to copy 24 B draft picks");
        }
    });
    return true;
}

// === HERD_MUSA_BGEN_MTP_PACKED (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:21542) ===
    static const bool packed_on = [] {
        const char* v = std::getenv("HERD_MUSA_BGEN_MTP_PACKED");
        return !(v && v[0] == '0');
    }();
    const int N = int(active_b.size());
    const int burst = sym_tiktok_burst();
    const bool true_r16 = (N > 8) && musa_b16_true_r16_enabled();
    const int n_groups = (N <= 8 || true_r16) ? 2 : ((N + 3) / 4); // N=4..8 -> 2, N=9..16 true_r16 -> 2 (<=8 slots/16 rows), else 3..4 (<=4 slots/8 rows)
    const int max_g = (N + n_groups - 1) / n_groups;
    const int max_g_cap = true_r16 ? 8 : 4;
    const int max_rows = 2 * max_g;
    if (!packed_on || N < 4 || N > 16 || n_groups < 2 || n_groups > 4 ||

// === HERD_MUSA_CDM_PACKED_COPY_OVERLAP (setup) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:21654) ===
    static const bool packed_copy_overlap_on = [] {
        const char* v = std::getenv("HERD_MUSA_CDM_PACKED_COPY_OVERLAP");
        return v && v[0] == '1';
    }();
    cudaEvent_t ev_dr = nullptr;
    cudaStream_t st1_copy = nullptr;
    cudaEvent_t ev_pre_copy1 = nullptr;
    cudaEvent_t ev_post_copy1 = nullptr;
    cudaSetDevice(1);
    if (cudaEventCreateWithFlags(&ev_dr, cudaEventDisableTiming) != cudaSuccess) {
        (void)cudaGetLastError();
        e0.recorded_ = e0.recorded_ || prev_rec0;
        e1->recorded_ = e1->recorded_ || prev_rec1;
        cudaSetDevice(prev_dev);
        return false;
    }
    if (packed_copy_overlap_on) {
        if (cudaStreamCreateWithFlags(&st1_copy, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_pre_copy1, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_post_copy1, cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError();
            if (ev_post_copy1) (void)cudaEventDestroy(ev_post_copy1);
            if (ev_pre_copy1) (void)cudaEventDestroy(ev_pre_copy1);
            if (st1_copy) (void)cudaStreamDestroy(st1_copy);
            st1_copy = nullptr; ev_pre_copy1 = nullptr; ev_post_copy1 = nullptr;
        }
    }

// === HERD_MUSA_CDM_PACKED_COPY_OVERLAP (launch block) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:22317) ===
            const bool overlap_packed_st1 = (sub_m >= 2 && defer_st1 && defer_st1->n > 0 &&
                                             st1_copy && ev_pre_copy1 && ev_post_copy1);
            if (overlap_packed_st1) {
                // Wave CDM-2 (O-16): Fire multi-slot 13-layer GDN state_ D2D restores onto st1_copy
                // IN PARALLEL with batched blk.40 DRW2B/DRBT compute (~66 MiB + 105 MiB draft lm_head)!
                packed_check_cuda(cudaEventRecord(ev_pre_copy1, st1), "record pre-copy1 packed");
                packed_check_cuda(cudaStreamWaitEvent(st1_copy, ev_pre_copy1, 0), "wait pre-copy1 packed");
                for (int di = 0; di < defer_st1->n; ++di) {
                    const auto& it = defer_st1->items[di];
                    if (it.bytes > 0 && it.dst && it.src) {
                        packed_check_cuda(cudaMemcpyAsync(it.dst, it.src, it.bytes,
                                                          cudaMemcpyDeviceToDevice, st1_copy),
                                          "async packed GPU1 state restore");
                    }
                }
                packed_check_cuda(cudaEventRecord(ev_post_copy1, st1_copy), "record post-copy1 packed");
                defer_st1->n = 0;
            }

// === HERD_MUSA_DRW2B_R16_GRAPH (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:22385) ===
                // Wave X20-A S80 empirical fix: B=16 DRW2B creates up to 128+ distinct random hit-subset
                // graph keys, paying ~3.64 ms/beat in cold MUSA Graph capture + LRU evictions of the hot
                // 40-layer main-model graph! Launch single-layer blk.40 eagerly unless explicitly opted in.
                static const bool drw2b_r16_graph = []() noexcept -> bool {
                    const char* v = std::getenv("HERD_MUSA_DRW2B_R16_GRAPH");
                    return v && v[0] == '1' && v[1] == '\0';
                }();
                if (prof.gpu(bp::Gpu::dr, [&] {
                        return sym_pp_draft_rows_and_batch_fused_argmax(
                            q4_1, pending_drwb->hit_seqs, pending_drwb->hit_tok1, pending_drwb->hit_pos,
                            pending_drwb->hit_n, sub_seqs, sub_toks, sub_hn_offs, sub_m,
                            ded_d_picks, ded_h_picks, drbt_slot, drw2b_r16_graph);

// === HERD_MUSA_B2_SUFFIX_MTP (musa_b2_cli_lookup_value) (CASCADE_STRIP_OFF, features/grouped-moe/src/seams.cpp:23134) ===
// Wave CDM-13A: Read CLI `--lookup N` (default 3, matching upstream strata-poly main.cpp).
// Strictly noexcept, heap-free, cached once per process; returns 0 when `--lookup 0` is passed.
int musa_b2_cli_lookup_value() noexcept {
    static const int cached = []() noexcept -> int {
        int lookup = 3;
        FILE* f = std::fopen("/proc/self/cmdline", "rb");
        if (!f) return lookup;
        size_t arg_idx = 0;
        bool next_is_lookup = false;
        char tok[64];
        size_t len = 0;
        bool overflow = false;
        auto finish_tok = [&](bool is_eof) noexcept {
            if (is_eof && len == 0 && !overflow) return;
            if (arg_idx > 0) {
                if (!overflow) {
                    tok[len] = '\0';
                    if (next_is_lookup) {
                        lookup = std::atoi(tok);
                        next_is_lookup = false;
                    } else if (std::strcmp(tok, "--lookup") == 0) {
                        next_is_lookup = true;
                    } else if (std::strncmp(tok, "--lookup=", 9) == 0) {
                        lookup = std::atoi(tok + 9);
                    }
                } else {
                    next_is_lookup = false;
                }
            }
            ++arg_idx;
            len = 0;
            overflow = false;
        };
        int ch = 0;
        while ((ch = std::fgetc(f)) != EOF) {
            if (ch == '\0') {
                finish_tok(false);
            } else if (!overflow) {
                if (len + 1 < sizeof(tok)) {
                    tok[len++] = static_cast<char>(ch);
                } else {
                    overflow = true;
                }
            }
        }
        finish_tok(true);
        std::fclose(f);
        return std::max(0, lookup);
    }();
    return cached;
}

// === HERD_MUSA_BGEN_MTP_TIKTOK (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/seams.cpp:23194) ===
    static const bool bgen_mtp_tiktok_on = [] {
        const char* v = std::getenv("HERD_MUSA_BGEN_MTP_TIKTOK");
        return !(v && v[0] == '0');
    }();
    const int burst = sym_tiktok_burst();
    const int N = int(active_b.size());
    if (!bgen_mtp_tiktok_on || N < 2 ||

// === HERD_MUSA_B2_WLEN3 (TikMtpSlot dead multi-step/suffix/sibling/pingpong fields) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:23219) ===
    struct TikMtpSlot {
        int b = 0;
        int seq = 0;
        int32_t toks[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int wlen = 1;
        int mtp_wlen = 1;
        float* snap0 = nullptr;
        float* snap1 = nullptr;
        int snap_key = 0;
        uint8_t parity0 = 0;
        uint8_t parity1 = 0;
        float ema_acc = 0.65f;
        bool use_wlen3 = false;
        float suffix_ema = 0.50f;
        int suffix_miss_streak = 0;
        int suffix_cooldown = 0;
        int32_t diag_top4[4] = {-1, -1, -1, -1};
        bool diag_has_top4 = false;
        int diag_total = 0;
        int diag_hit[4] = {0, 0, 0, 0};
        bool is_sibling_tree = false;
        int last_hit_branch = 0;
        int sib_total = 0;
        int sib_hit[4] = {0, 0, 0, 0};
    };

// === HERD_MUSA_B2_WLEN3 / HERD_MUSA_B2_SPLIT_DRAFT / HERD_MUSA_B2_SUFFIX_* / HERD_MUSA_MTP_CONF_MIN_PROB / HERD_MUSA_B2_HYBRID_* / HERD_MUSA_MTP_TOP2_TREE (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:23252) ===
    // Wave M10-F: Optional B=2 2-Step Speculative MTP (wlen in {2, 3}, 0 extra VRAM):
    //   HERD_MUSA_B2_WLEN3=0 (default OFF until S80 A/B confirms net win)
    //   HERD_MUSA_B2_WLEN3=1 (Per-Slot Adaptive EMA with hysteresis [0.52, 0.62])
    //   HERD_MUSA_B2_WLEN3=2 (Forced wlen=3 for direct A/B roofline measurement)
    // Reuses upstream contiguous snapshot arenas with ZERO extra cudaMalloc:
    //   S[0] -> e.snap_[0..w-2] (requires snap_places_ >= w-1), S[1] -> e.step_snap_[0..w-2] (opt_.batch + 1 >= w-1).
    static const int b2_wlen3_mode = [] {
        const char* v = std::getenv("HERD_MUSA_B2_WLEN3");
        if (!v || v[0] == '\0' || v[0] == '0') return 0;
        if (v[0] == '2') return 2;
        return 1;
    }();
    static const bool b2_split_draft_env = [] {
        const char* v = std::getenv("HERD_MUSA_B2_SPLIT_DRAFT");
        return v && v[0] == '1';
    }();

    const bool b2_wlen3_ready =
        (b2_wlen3_mode > 0) && (N == 2) && !b2_split_draft_env &&
        (e0.opt_.window >= 3) && (e1->opt_.window >= 3) &&
        (e0.rec_n_ == 0 || (e0.snap_ && e0.snap_places_ >= 2 && e0.step_snap_ && e0.opt_.batch >= 1)) &&
        (e1->rec_n_ == 0 || (e1->snap_ && e1->snap_places_ >= 2 && e1->step_snap_ && e1->opt_.batch >= 1)) &&
        (e1->wlogits_rows_ >= 5) &&
        (e0.card_rows() >= 3 * e0.n_used_) && (e1->card_rows() >= 3 * e1->n_used_) &&
        sym_pp_can_take_pair(&e0, 3);

    // Wave CDM-13A: B=2 0-VRAM Hybrid Multi-Step Speculative Decode (GPU MTP 1-step + CPU SuffixDrafter, wlen=2..4).
    // Default ON whenever CLI --lookup > 0 and HERD_MUSA_B2_SUFFIX_MTP != "0"; strictly 0-overhead when --lookup 0.
    static const bool b2_suffix_mtp_env = [] {
        const char* v = std::getenv("HERD_MUSA_B2_SUFFIX_MTP");
        return !(v && v[0] == '0');
    }();
    static const int b2_suffix_max_env = [] {
        const char* v = std::getenv("HERD_MUSA_B2_SUFFIX_MAX");
        if (!v || v[0] == '\0') return 2;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v) return 2;
        return int(std::clamp<long>(parsed, 0, 2));
    }();
    static const int b2_suffix_min_match_env = [] {
        const char* v = std::getenv("HERD_MUSA_B2_SUFFIX_MIN_MATCH");
        if (!v || v[0] == '\0') return 6;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || *end != '\0') return 6;
        return int(std::clamp<long>(parsed, 3, 16));
    }();
    static const bool b2_suffix_gate_env = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_B2_SUFFIX_GATE");
        if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_B2_SUFFIX_GATE='%s' "
                     "(expected 0|1); refusing to guess\n",
                     v);
        std::abort();
    }();
    // Wave X68: Default-OFF, fail-closed confidence gate for 2-step MTP (DRW2S2 / DRFT2 / fallback).
    //   unset | "" | "0" -> disabled (0.0f)
    //   valid float in (0.0, 1.0] -> drop g_next2 to -1 (next_wlen: 3 -> 2) when step-0/step-1 prob < threshold
    //   invalid (negative, > 1, 0.0, NaN, Inf, non-numeric, leading/trailing junk) -> FATAL + abort
    static const float b2_mtp_conf_min_prob = []() noexcept -> float {
        const char* v = std::getenv("HERD_MUSA_MTP_CONF_MIN_PROB");
        if (!v || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return 0.0f;
        if (std::isspace(static_cast<unsigned char>(v[0]))) {
            std::fprintf(stderr,
                         "[herd-musa] FATAL: invalid HERD_MUSA_MTP_CONF_MIN_PROB='%s' "
                         "(expected unset, '', '0', or float in (0.0, 1.0]); refusing to guess\n",
                         v);
            std::abort();
        }
        errno = 0;
        char* end = nullptr;
        const float parsed = std::strtof(v, &end);
        if (end == v || *end != '\0' || errno == ERANGE || !std::isfinite(parsed) ||
            !(parsed > 0.0f && parsed <= 1.0f)) {
            std::fprintf(stderr,
                         "[herd-musa] FATAL: invalid HERD_MUSA_MTP_CONF_MIN_PROB='%s' "
                         "(expected unset, '', '0', or float in (0.0, 1.0]); refusing to guess\n",
                         v);
            std::abort();
        }
        return parsed;
    }();
    const int b2_lookup_val = musa_b2_cli_lookup_value();
    auto b2_window_capacity_ok = [&](int w) noexcept -> bool {
        if (w <= 2) return true;
        const int need_snaps = w - 1;
        return (e0.opt_.window >= w) && (e1->opt_.window >= w) &&
               (e0.rec_n_ == 0 || (e0.snap_ && e0.snap_places_ >= need_snaps &&
                                   e0.step_snap_ && (e0.opt_.batch + 1) >= need_snaps)) &&
               (e1->rec_n_ == 0 || (e1->snap_ && e1->snap_places_ >= need_snaps &&
                                    e1->step_snap_ && (e1->opt_.batch + 1) >= need_snaps)) &&
               (e0.wlogits_rows_ >= w) && (e1->wlogits_rows_ > w) &&
               (e0.card_rows() >= w * e0.n_used_) && (e1->card_rows() >= w * e1->n_used_) &&
               sym_pp_can_take_pair(&e0, w);
    };
    const int max_wlen = std::min(2 + b2_suffix_max_env, 4);
    int b2_suffix_max_extra = 0;
    if (b2_suffix_mtp_env && b2_suffix_max_env > 0 && b2_lookup_val > 0 &&
        (N == 2) && !b2_wlen3_ready && !b2_split_draft_env && !gm::sym_pp_gpu0_draft_enabled_by_env()) {
        for (int w = max_wlen; w >= 3; --w) {
            if (b2_window_capacity_ok(w)) {
                b2_suffix_max_extra = w - 2;
                break;
            }
        }
    }
    const bool b2_suffix_mtp_ready = (b2_suffix_max_extra > 0);

    // Wave X13-A: B=2 0-VRAM Hybrid Multi-Step Speculative Decode (wlen=4..8, MTP K=1..3 + Suffix continuation).
    // Strictly opt-in via HERD_MUSA_B2_HYBRID_MAX_WLEN=4..8 + HERD_MUSA_B2_MTP_STEPS=1|2|3 (0 impact when unset/0).
    // Zero extra cudaMalloc: automatically clamps max_wlen to engine snap_places_, step_snap_ (opt_.batch+1),
    // and wlogits_rows_ >= w + mtp_steps (--batch 2 clamps <= 4; --batch 8 --window 8 unlocks full wlen = 8).
    const int b2_hybrid_req_wlen = musa_b2_hybrid_max_wlen();
    const int b2_hybrid_mtp_steps = musa_b2_mtp_steps();
    int b2_hybrid_max_wlen = 0;
    if (b2_hybrid_req_wlen >= 4 && (N == 2) && !b2_split_draft_env) {
        for (int w = b2_hybrid_req_wlen; w >= 3; --w) {
            if (b2_window_capacity_ok(w) && e1->wlogits_rows_ >= w + b2_hybrid_mtp_steps) {
                b2_hybrid_max_wlen = w;
                break;
            }
        }
    }
    const bool b2_hybrid_ready = (b2_hybrid_max_wlen >= 3);
    const int b2_top2_tree_mode = musa_mtp_top2_tree_mode();
    const int b2_top2_tree_req_wlen = (b2_top2_tree_mode == 2) ? 4 : ((b2_top2_tree_mode == 1) ? 3 : 0);
    const bool b2_top2_tree_ready =
        (b2_top2_tree_req_wlen >= 3) && (N == 2) && !b2_wlen3_ready && !b2_hybrid_ready && !b2_split_draft_env &&
        herd_q4_fp16_sibling_tree_enabled && herd_q4_fp16_sibling_tree_enabled() &&
        herd_q4_fp16_sibling_tree_supported && herd_q4_fp16_sibling_tree_supported(&e0, b2_top2_tree_req_wlen) &&
        herd_q4_fp16_sibling_tree_supported(e1, b2_top2_tree_req_wlen) &&
        herd_q4_fp16_sibling_tree_arm && herd_q4_fp16_sibling_tree_compact_kv &&
        herd_imma_gdn_conv_sibling_tree_arm && herd_q4_rec_sibling_tree_arm &&
        b2_window_capacity_ok(b2_top2_tree_req_wlen) &&
        (e1->wlogits_rows_ >= b2_top2_tree_req_wlen + 1) &&
        musa_mtp_topk_diag_buffers(0, nullptr, nullptr) &&
        musa_mtp_topk_diag_buffers(1, nullptr, nullptr);
    const int dr0_dst = b2_wlen3_ready
                            ? 3
                            : (b2_hybrid_ready
                                   ? b2_hybrid_max_wlen
                                   : (b2_suffix_mtp_ready
                                          ? (2 + b2_suffix_max_extra)
                                          : (b2_top2_tree_ready ? b2_top2_tree_req_wlen : 2)));
    const int kDr1Dst = dr0_dst + 1;
    const int kDr2Dst = dr0_dst + 2;
    const bool b2_wlen4_ready = b2_hybrid_ready && b2_hybrid_mtp_steps >= 3 && b2_hybrid_max_wlen >= 4;
    [[maybe_unused]] const bool use_multi_snap = b2_wlen3_ready || b2_suffix_mtp_ready || b2_hybrid_ready || b2_top2_tree_ready;

// === HERD_MUSA_CDM_COPY_OVERLAP / HERD_MUSA_GDN_PINGPONG / HERD_MUSA_B2_GPU0_DRAFT / HERD_MUSA_B2_SPLIT_DRAFT (tiktok setup & guards) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:23451) ===
    static const bool cdm_copy_overlap = [] {
        const char* v = std::getenv("HERD_MUSA_CDM_COPY_OVERLAP");
        return v && v[0] == '1';
    }();
    cudaEvent_t ev_dr = nullptr;
    cudaStream_t st1_copy = nullptr;
    cudaEvent_t ev_pre_copy1 = nullptr;
    cudaEvent_t ev_post_copy1 = nullptr;
    if (N == 2) {
        cudaSetDevice(1);
        if (cudaEventCreateWithFlags(&ev_dr, cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError();
            e0.recorded_ = e0.recorded_ || prev_rec0;
            e1->recorded_ = e1->recorded_ || prev_rec1;
            cudaSetDevice(prev_dev);
            return false;
        }
        if (cdm_copy_overlap) {
            if (cudaStreamCreateWithFlags(&st1_copy, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_pre_copy1, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_post_copy1, cudaEventDisableTiming) != cudaSuccess) {
                (void)cudaGetLastError();
                if (ev_post_copy1) (void)cudaEventDestroy(ev_post_copy1);
                if (ev_pre_copy1) (void)cudaEventDestroy(ev_pre_copy1);
                if (st1_copy) (void)cudaStreamDestroy(st1_copy);
                st1_copy = nullptr; ev_pre_copy1 = nullptr; ev_post_copy1 = nullptr;
            }
        }
    }

    auto* q4_0_pp = dynamic_cast<strata::poly::Qwen4*>(&e0);
    auto* q4_1 = dynamic_cast<strata::poly::Qwen4*>(e1);
    const bool use_pingpong =
        musa_gdn_pingpong_enabled() &&
        e0.rec_n_ > 0 && e1->rec_n_ > 0 &&
        q4_0_pp != nullptr && q4_1 != nullptr &&
        musa_leapquant_rec_pingpong_ready();

    struct CleanupGuard {
        strata::poly::Engine* e0p;
        strata::poly::Engine* e1p;
        int h0, h1, pdev;
        bool pr0, pr1;
        cudaEvent_t ev;
        cudaStream_t st1_cp;
        cudaEvent_t ev_pre_cp;
        cudaEvent_t ev_post_cp;
        std::vector<TikMtpSlot>* pp_slots;
        cudaStream_t st0_g;
        cudaStream_t st1_g;
        bool use_pp;
        ~CleanupGuard() {
            g_rec_state_banks = {};
            cudaSetDevice(1);
            if (use_pp && pp_slots && e1p->rec_n_ > 0) {
                bool did1 = false;
                for (auto& sl_p : *pp_slots) {
                    if (sl_p.parity1 && sl_p.snap1) {
                        (void)cudaMemcpyAsync(seq_state_ptr(e1p, sl_p.seq), sl_p.snap1,
                                              size_t(e1p->rec_n_) * sizeof(float),
                                              cudaMemcpyDeviceToDevice, st1_g);
                        sl_p.parity1 = 0;
                        did1 = true;
                    }
                }
                if (did1) (void)cudaStreamSynchronize(st1_g);
            }
            if (ev_post_cp) (void)cudaEventDestroy(ev_post_cp);
            if (ev_pre_cp) (void)cudaEventDestroy(ev_pre_cp);
            if (st1_cp) (void)cudaStreamDestroy(st1_cp);
            if (ev) (void)cudaEventDestroy(ev);
            try { e1p->hold(h1); } catch (...) {}
            cudaSetDevice(0);
            if (use_pp && pp_slots && e0p->rec_n_ > 0) {
                bool did0 = false;
                for (auto& sl_p : *pp_slots) {
                    if (sl_p.parity0 && sl_p.snap0) {
                        (void)cudaMemcpyAsync(seq_state_ptr(e0p, sl_p.seq), sl_p.snap0,
                                              size_t(e0p->rec_n_) * sizeof(float),
                                              cudaMemcpyDeviceToDevice, st0_g);
                        sl_p.parity0 = 0;
                        did0 = true;
                    }
                }
                if (did0) (void)cudaStreamSynchronize(st0_g);
            }
            try { e0p->hold(h0); } catch (...) {}
            e0p->recorded_ = e0p->recorded_ || pr0;
            e1p->recorded_ = e1p->recorded_ || pr1;
            cudaSetDevice(pdev);
        }
    } cg{&e0, e1, home0, home1, prev_dev, prev_rec0, prev_rec1, ev_dr, st1_copy, ev_pre_copy1, ev_post_copy1,
         &S, st0, st1, use_pingpong};
    size_t lds_b = 0;
    void* lds = imma_lookup_decode_scratch(e1, &lds_b);
    const int dr = std::max(1, std::min(e1->draft_rows(), e1->n_vocab_));

    // Wave CDM-11: Optional GPU0 blk.40 mini-engine (HERD_MUSA_B2_GPU0_DRAFT=1) overlapping wait_dr=1.64ms.
    // Strictly gated to N==2, non-suffix_mtp, non-split_draft so GPU1 launches stage1(nxt) with 0 ms draft bubble
    // while GPU0 serializes keep_gpu0(cur) -> recv_hn -> e_dr0 DRW2/DRFT (1- or 2-step) -> stage0(cur) via same-card events.
    Qwen4* q4_dr0 = (N == 2 && !b2_split_draft_env && !b2_suffix_mtp_ready && q4_1)
                        ? musa_gpu0_draft_lookup(&e0)
                        : nullptr;
    bool use_gpu0_draft = (q4_dr0 != nullptr && q4_dr0->st_ != nullptr &&
                           q4_dr0->d_picks_ != nullptr && q4_dr0->h_picks_ != nullptr &&
                           q4_dr0->wlogits_rows_ > dr0_dst &&
                           (!b2_wlen3_ready || (dr0_dst + 1 == kDr1Dst && q4_dr0->wlogits_rows_ > kDr1Dst)) &&
                           (!b2_wlen4_ready || (dr0_dst + 2 == kDr2Dst && q4_dr0->wlogits_rows_ > kDr2Dst)));
    cudaStream_t st_dr0 = use_gpu0_draft ? static_cast<cudaStream_t>(q4_dr0->st_) : nullptr;
    cudaEvent_t ev_st0_done = nullptr;
    cudaEvent_t ev_dr0 = nullptr;
    int home_dr0 = use_gpu0_draft ? q4_dr0->bound_ : 0;
    int64_t dr0_pos_enter[2] = {0, 0};
    bool dr0_drw2_dirty[2] = {false, false};
    if (use_gpu0_draft) {
        cudaSetDevice(0);
        if (cudaEventCreateWithFlags(&ev_st0_done, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_dr0, cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError();
            if (ev_dr0) { (void)cudaEventDestroy(ev_dr0); ev_dr0 = nullptr; }
            if (ev_st0_done) { (void)cudaEventDestroy(ev_st0_done); ev_st0_done = nullptr; }
            use_gpu0_draft = false;
            q4_dr0 = nullptr;
            st_dr0 = nullptr;
        }
    }
    struct Dr0CleanupGuard {
        Qwen4* dr0p;
        int hdr0;
        cudaEvent_t ev0;
        cudaEvent_t evd;
        ~Dr0CleanupGuard() {
            cudaSetDevice(0);
            if (evd) (void)cudaEventDestroy(evd);
            if (ev0) (void)cudaEventDestroy(ev0);
            if (dr0p) {
                try { dr0p->hold(hdr0); } catch (...) {}
            }
        }
    } dr0_cg{q4_dr0, home_dr0, ev_st0_done, ev_dr0};

    // Wave M4-C / M6-D: Optional cooperative GPU0 O-22b split_lmhead during B=2 draft(cur).
    // Real 2x MTT S80 11-arm A/B proved split_draft loses -2.77..-6.51 tok/s (cross-GPU BAR2 sync
    // overhead > 0.23 ms saved) and lowers MTP accept rate; keep opt-in via HERD_MUSA_B2_SPLIT_DRAFT=1.
    int b2_split_b = 0;
#if defined(__MUSA_BUILD__)
    if (N == 2 && b2_split_draft_env && q4_1 &&
        gm::sym_split_lmhead_enabled_by_env() && !gm::sym_ep2_is_ready() &&
        !compact_draft_vocab_env_configured()) {
        const auto* out_u4 = gm::imma_lookup_u4_dense(e1->output_.p);
        const int total_dr_blocks = (dr + 63) / 64;
        const int split_b = total_dr_blocks / 2;
        if (out_u4 && out_u4->is_u3 && split_b >= 1 && total_dr_blocks > split_b &&
            gm::sym_lmhead_split_ensure(*out_u4)) {
            b2_split_b = split_b;
        }
    }
#else
    (void)b2_split_draft_env;
#endif

// === HERD_MUSA_GDN_PINGPONG (pp0/pp1/reconcile helpers) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:23620) ===
    auto pp0_snap = [&](int idx) noexcept -> float* {
        const auto& sl_p = S[size_t(idx)];
        return (use_pingpong && sl_p.parity0) ? e0.state_ : sl_p.snap0;
    };
    auto pp0_key = [&](int idx) noexcept -> int {
        const auto& sl_p = S[size_t(idx)];
        return (use_pingpong && sl_p.parity0) ? (sl_p.snap_key | 0x1000) : sl_p.snap_key;
    };
    auto arm_pp0 = [&](int idx) noexcept -> RecStateBanksGuard {
        const auto& sl_p = S[size_t(idx)];
        return RecStateBanksGuard(&e0, sl_p.snap0, e0.state_, use_pingpong && sl_p.parity0 != 0);
    };
    auto pp1_snap = [&](int idx) noexcept -> float* {
        const auto& sl_p = S[size_t(idx)];
        return (use_pingpong && sl_p.parity1) ? e1->state_ : sl_p.snap1;
    };
    auto pp1_key = [&](int idx) noexcept -> int {
        const auto& sl_p = S[size_t(idx)];
        return (use_pingpong && sl_p.parity1) ? (sl_p.snap_key | 0x1000) : sl_p.snap_key;
    };
    auto arm_pp1 = [&](int idx) noexcept -> RecStateBanksGuard {
        const auto& sl_p = S[size_t(idx)];
        return RecStateBanksGuard(e1, sl_p.snap1, e1->state_, use_pingpong && sl_p.parity1 != 0);
    };
    auto reconcile_pingpong_to_bank0 = [&](int only_idx = -1) {
        if (!use_pingpong) return;
        const int i_begin = (only_idx >= 0) ? only_idx : 0;
        const int i_end = (only_idx >= 0) ? (only_idx + 1) : N;
        bool any1 = false;
        for (int idx = i_begin; idx < i_end; ++idx) {
            auto& sl_p = S[size_t(idx)];
            if (sl_p.parity1 && e1->rec_n_ > 0 && sl_p.snap1) {
                if (!any1) {
                    bgen_check_cuda(cudaSetDevice(1), "select GPU1 for ping-pong reconcile");
                    any1 = true;
                }
                bgen_check_cuda(cudaMemcpyAsync(seq_state_ptr(e1, sl_p.seq), sl_p.snap1,
                                                size_t(e1->rec_n_) * sizeof(float),
                                                cudaMemcpyDeviceToDevice, st1),
                                "reconcile GPU1 ping-pong state to bank0");
                sl_p.parity1 = 0;
            }
        }
        bool any0 = false;
        for (int idx = i_begin; idx < i_end; ++idx) {
            auto& sl_p = S[size_t(idx)];
            if (sl_p.parity0 && e0.rec_n_ > 0 && sl_p.snap0) {
                if (!any0) {
                    bgen_check_cuda(cudaSetDevice(0), "select GPU0 for ping-pong reconcile");
                    any0 = true;
                }
                bgen_check_cuda(cudaMemcpyAsync(seq_state_ptr(&e0, sl_p.seq), sl_p.snap0,
                                                size_t(e0.rec_n_) * sizeof(float),
                                                cudaMemcpyDeviceToDevice, st0),
                                "reconcile GPU0 ping-pong state to bank0");
                sl_p.parity0 = 0;
            }
        }
    };

// === HERD_MUSA_MTP_TOP2_TREE (finish_profile summary) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:23730) ===
        if (b2_top2_tree_ready) {
            int stot = 0, shit[4] = {0, 0, 0, 0};
            std::fprintf(stderr, "[x96-sib-tree] mode=%d", b2_top2_tree_mode);
            for (int i = 0; i < N; ++i) {
                const auto& st = S[size_t(i)];
                stot += st.sib_total;
                for (int k = 0; k < 4; ++k) shit[k] += st.sib_hit[k];
                std::fprintf(stderr, " slot%d(n=%d miss=%d h1=%d h2=%d h3=%d)",
                             st.b, st.sib_total, st.sib_hit[0], st.sib_hit[1], st.sib_hit[2], st.sib_hit[3]);
            }
            const double d = stot > 0 ? (100.0 / double(stot)) : 0.0;
            std::fprintf(stderr, " | all(n=%d miss=%.2f%% h1=%.2f%% h2=%.2f%% h3=%.2f%% acc=%.2f%%)\n",
                         stot, shit[0] * d, shit[1] * d, shit[2] * d, shit[3] * d,
                         (shit[1] + shit[2] + shit[3]) * d);
            std::fflush(stderr);
        }

// === HERD_MUSA_B2_GPU0_DRAFT / HERD_MUSA_B2_WLEN3 / HERD_MUSA_MTP_TOP2_TREE (dr0/step2 helpers) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:23749) ===
    auto can_guess_step2 = [&](const SymSlotLayout& sl, int64_t pos) noexcept -> bool {
        return can_guess_next(sl, pos) &&
               (sl.produced + 2 < sl.max_new) &&
               (static_cast<long long>(sl.held.size()) + 4 <= e0.max_context()) &&
               (pos + 3 <= e0.opt_.max_context) &&
               !e1->image_at(pos + 2);
    };

    auto launch_draft_slot_step = [&](int idx, int32_t tok, int step_i, int dst_off, int host_slot,
                                      cudaEvent_t ev_mark, int split_blocks = 0,
                                      bool* gpu0_armed = nullptr,
                                      bool need_own = false) -> bool {
        const SymSlotLayout& sl = slots[S[size_t(idx)].b];
        cudaSetDevice(1);
        e1->hold(S[size_t(idx)].seq);
        if (step_i == 0) {
            if (!can_guess_next(sl, e1->pos_)) return false;
        } else {
            if (tok < 0 || !can_guess_step2(sl, e1->pos_)) return false;
        }
        e1->cover(e1->pos_ + step_i + 1);
        const bool submitted = prof.gpu(bp::Gpu::dr, [&] {
            const bool fused_ok = (q4_1 && sym_pp_draft_step_fused_argmax(
                q4_1, tok, step_i, e1->d_picks_ + dst_off, e1->h_picks_ + dst_off,
                dst_off, host_slot, split_blocks, need_own));
            if (fused_ok) {
                if (gpu0_armed) *gpu0_armed = false;
            } else {
#if defined(__MUSA_BUILD__)
                if (gpu0_armed && *gpu0_armed) {
                    gm::sym_lmhead_abort_gpu0_wait(st1);
                    *gpu0_armed = false;
                }
                if (step_i == 0 && (musa_mtp_top2_tree_mode() > 0 || musa_mtp_topk_diag_enabled())) {
                    int32_t *d_top4 = nullptr, *h_top4 = nullptr;
                    if (musa_mtp_topk_diag_buffers(1, &d_top4, &h_top4) && d_top4 && h_top4) {
                        (void)cudaMemsetAsync(d_top4, 0xFF, 4 * sizeof(int32_t), st1);
                        (void)cudaMemcpyAsync(h_top4, d_top4, 4 * sizeof(int32_t), cudaMemcpyDeviceToHost, st1);
                    }
                }
#else
                if (gpu0_armed) *gpu0_armed = false;
#endif
                e1->draft_step(tok, step_i);
                if (!(lds && likeliest_rows_musa(e1->logits_, dr, 1, e1->d_picks_ + dst_off,
                                                 lds, imma_work_scratch_bytes(lds_b), e1->st_))) {
                    strata::poly::likeliest(e1->logits_, dr, e1->d_picks_ + dst_off, e1->st_);
                }
                bgen_check_cuda(cudaMemcpyAsync(e1->h_picks_ + dst_off, e1->d_picks_ + dst_off,
                                                sizeof(*e1->h_picks_), cudaMemcpyDeviceToHost, st1), "copy native draft pick");
            }
            return true;
        });
        if (submitted) prof.record_draft(bp::Draft::fallback);
        // Critical invariant (Wave M10-F): ONLY step_i == 0 commits exact hn_[0] at pos_;
        // step_i >= 1 uses approximate `own` residual, so NEVER clobber ahead_pos_/ahead_tok_!
        if (step_i == 0) {
            e1->ahead_pos_ = e1->pos_;
            e1->ahead_tok_ = tok;
        }
        if (ev_mark) bgen_check_cuda(cudaEventRecord(ev_mark, st1), "record native draft completion");
        return true;
    };

    auto launch_draft_slot = [&](int idx, int dst_off, int host_slot, cudaEvent_t ev_mark,
                                 int split_blocks = 0, bool* gpu0_armed = nullptr) -> bool {
        const SymSlotLayout& sl = slots[S[size_t(idx)].b];
        return launch_draft_slot_step(idx, sl.next, 0, dst_off, host_slot, ev_mark, split_blocks, gpu0_armed,
                                      /*need_own=*/false);
    };

    // Wave CDM-11 helpers for GPU0 blk.40 mini-engine e_dr0 (all GPU0 work serialized via same-card events).
    size_t lds_dr0_b = 0;
    void* lds_dr0 = use_gpu0_draft ? imma_lookup_decode_scratch(q4_dr0, &lds_dr0_b) : nullptr;
    auto launch_dr0_slot_step0 = [&](int idx, int dst_off, int host_slot, cudaEvent_t ev_mark) -> bool {
        const SymSlotLayout& sl = slots[S[size_t(idx)].b];
        cudaSetDevice(0);
        q4_dr0->hold(S[size_t(idx)].seq);
        if (!can_guess_next(sl, q4_dr0->pos_)) return false;
        q4_dr0->cover(q4_dr0->pos_ + 1);
        const bool fused_ok = sym_pp_draft_step_fused_argmax(
            q4_dr0, sl.next, /*i=*/0, q4_dr0->d_picks_ + dst_off, q4_dr0->h_picks_ + dst_off,
            dst_off, host_slot, /*split_blocks=*/0, /*need_own=*/false, /*at_slot_base=*/4);
        if (!fused_ok) {
#if defined(__MUSA_BUILD__)
            if (musa_mtp_top2_tree_mode() > 0 || musa_mtp_topk_diag_enabled()) {
                int32_t *d_top4 = nullptr, *h_top4 = nullptr;
                if (musa_mtp_topk_diag_buffers(0, &d_top4, &h_top4) && d_top4 && h_top4) {
                    (void)cudaMemsetAsync(d_top4, 0xFF, 4 * sizeof(int32_t), st_dr0);
                    (void)cudaMemcpyAsync(h_top4, d_top4, 4 * sizeof(int32_t), cudaMemcpyDeviceToHost, st_dr0);
                }
            }
#endif
            q4_dr0->draft_step(sl.next, 0);
            if (!(lds_dr0 && likeliest_rows_musa(q4_dr0->logits_, dr, 1, q4_dr0->d_picks_ + dst_off,
                                                 lds_dr0, imma_work_scratch_bytes(lds_dr0_b), q4_dr0->st_))) {
                strata::poly::likeliest(q4_dr0->logits_, dr, q4_dr0->d_picks_ + dst_off, q4_dr0->st_);
            }
            bgen_check_cuda(cudaMemcpyAsync(q4_dr0->h_picks_ + dst_off, q4_dr0->d_picks_ + dst_off,
                                            sizeof(*q4_dr0->h_picks_), cudaMemcpyDeviceToHost, st_dr0),
                            "copy GPU0 draft pick");
        }
        prof.record_draft(bp::Draft::fallback);
        q4_dr0->ahead_pos_ = q4_dr0->pos_;
        q4_dr0->ahead_tok_ = sl.next;
        if (ev_mark) bgen_check_cuda(cudaEventRecord(ev_mark, st_dr0), "record GPU0 draft completion");
        return true;
    };

    auto keep_dr0 = [&](int idx, int kept) {
        cudaSetDevice(0);
        q4_dr0->hold(S[size_t(idx)].seq);
        const int first = (q4_dr0->ahead_pos_ == q4_dr0->pos_ && S[size_t(idx)].toks[0] == q4_dr0->ahead_tok_) ? 1 : 0;
        q4_dr0->draft_rows(S[size_t(idx)].toks, first, kept);
        q4_dr0->pos_ += kept;
        q4_dr0->ahead_pos_ = -1;
        q4_dr0->win_ = 0;
        dr0_drw2_dirty[idx] = false;
    };

    auto keep_gpu1_main_only = [&](int idx, int kept) {
        const auto timing = prof.time(bp::Host::emit_keep);
        cudaSetDevice(1);
        e1->hold(S[size_t(idx)].seq);
        if (S[size_t(idx)].is_sibling_tree) {
            const int snap_slot = S[size_t(idx)].last_hit_branch;
            if (snap_slot < S[size_t(idx)].wlen - 1 && e1->rec_n_ > 0 && S[size_t(idx)].snap1) {
                const float* snap_src = S[size_t(idx)].snap1 + size_t(snap_slot) * size_t(e1->rec_n_);
                bgen_check_cuda(cudaMemcpyAsync(e1->state_, snap_src, size_t(e1->rec_n_) * sizeof(float),
                                                cudaMemcpyDeviceToDevice, st1), "restore GPU1 sibling snapshot");
            }
            if (snap_slot >= 1 && herd_q4_fp16_sibling_tree_compact_kv) {
                if (!herd_q4_fp16_sibling_tree_compact_kv(e1, e1->pos_, snap_slot)) {
                    throw std::runtime_error("GPU1 sibling-tree compact_kv failed");
                }
            }
            if (kept < S[size_t(idx)].wlen) {
                e1->on_keep_truncate(e1->pos_ + kept, kept, S[size_t(idx)].wlen);
            }
        } else if (kept < S[size_t(idx)].wlen) {
            if (e1->rec_n_ > 0 && S[size_t(idx)].snap1) {
                if (use_pingpong && S[size_t(idx)].wlen <= 2) {
                    S[size_t(idx)].parity1 ^= 1u;
                } else {
                    const float* snap_src = S[size_t(idx)].snap1 + size_t(kept - 1) * size_t(e1->rec_n_);
                    bgen_check_cuda(cudaMemcpyAsync(e1->state_, snap_src, size_t(e1->rec_n_) * sizeof(float),
                                                    cudaMemcpyDeviceToDevice, st1), "restore GPU1 main snapshot");
                }
            }
            e1->on_keep_truncate(e1->pos_ + kept, kept, S[size_t(idx)].wlen);
        }
        e1->on_keep(e1->pos_, kept);
        e1->on_after_keep(e1->pos_ + kept);
        e1->pos_ += kept;
        e1->ahead_pos_ = -1;
        e1->stats_.tokens += kept;
        e1->win_ = 0;
    };

// === HERD_MUSA_GDN_PINGPONG / HERD_MUSA_MTP_TOP2_TREE / HERD_MUSA_B2_SUFFIX_MTP (keep_gpu0/1 & suffix helpers) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:23908) ===
    auto keep_gpu0 = [&](int idx, int kept) {
        const auto timing = prof.time(bp::Host::emit_keep);
        cudaSetDevice(0);
        e0.hold(S[size_t(idx)].seq);
        if (S[size_t(idx)].is_sibling_tree) {
            const int snap_slot = S[size_t(idx)].last_hit_branch;
            if (snap_slot < S[size_t(idx)].wlen - 1 && e0.rec_n_ > 0 && S[size_t(idx)].snap0) {
                const float* snap_src = S[size_t(idx)].snap0 + size_t(snap_slot) * size_t(e0.rec_n_);
                bgen_check_cuda(cudaMemcpyAsync(e0.state_, snap_src, size_t(e0.rec_n_) * sizeof(float),
                                                cudaMemcpyDeviceToDevice, st0), "restore GPU0 sibling snapshot");
            }
            if (snap_slot >= 1 && herd_q4_fp16_sibling_tree_compact_kv) {
                if (!herd_q4_fp16_sibling_tree_compact_kv(&e0, e0.pos_, snap_slot)) {
                    throw std::runtime_error("GPU0 sibling-tree compact_kv failed");
                }
            }
            if (kept < S[size_t(idx)].wlen) {
                e0.on_keep_truncate(e0.pos_ + kept, kept, S[size_t(idx)].wlen);
            }
        } else if (kept < S[size_t(idx)].wlen) {
            if (e0.rec_n_ > 0 && S[size_t(idx)].snap0) {
                if (use_pingpong && S[size_t(idx)].wlen <= 2) {
                    S[size_t(idx)].parity0 ^= 1u;
                } else {
                    const float* snap_src = S[size_t(idx)].snap0 + size_t(kept - 1) * size_t(e0.rec_n_);
                    bgen_check_cuda(cudaMemcpyAsync(e0.state_, snap_src, size_t(e0.rec_n_) * sizeof(float),
                                                    cudaMemcpyDeviceToDevice, st0), "restore GPU0 snapshot");
                }
            }
            e0.on_keep_truncate(e0.pos_ + kept, kept, S[size_t(idx)].wlen);
        }
        e0.on_keep(e0.pos_, kept);
        e0.on_after_keep(e0.pos_ + kept);
        e0.pos_ += kept;
        e0.ahead_pos_ = -1;
        e0.stats_.tokens += kept;
        e0.win_ = 0;
    };

    // Wave M10-R3a: Defer 13-layer main GDN state_ D2D restore past ev_dr on B=2 miss beats
    // (blk.40 draft never reads main 13-layer e1->state_; frees GPU0 ~80-120 us earlier, strict 0-ULP!).
    struct DeferredStateRestore {
        void* dst = nullptr;
        const void* src = nullptr;
        size_t bytes = 0;
    };

    auto keep_gpu1 = [&](int idx, int kept, DeferredStateRestore* defer_state = nullptr) {
        const auto timing = prof.time(bp::Host::emit_keep);
        cudaSetDevice(1);
        e1->hold(S[size_t(idx)].seq);
        if (S[size_t(idx)].is_sibling_tree) {
            const int snap_slot = S[size_t(idx)].last_hit_branch;
            if (snap_slot < S[size_t(idx)].wlen - 1 && e1->rec_n_ > 0 && S[size_t(idx)].snap1) {
                const float* snap_src = S[size_t(idx)].snap1 + size_t(snap_slot) * size_t(e1->rec_n_);
                if (defer_state) {
                    defer_state->dst = e1->state_;
                    defer_state->src = snap_src;
                    defer_state->bytes = size_t(e1->rec_n_) * sizeof(float);
                } else {
                    bgen_check_cuda(cudaMemcpyAsync(e1->state_, snap_src, size_t(e1->rec_n_) * sizeof(float),
                                                    cudaMemcpyDeviceToDevice, st1), "restore GPU1 sibling snapshot");
                }
            }
            if (snap_slot >= 1 && herd_q4_fp16_sibling_tree_compact_kv) {
                if (!herd_q4_fp16_sibling_tree_compact_kv(e1, e1->pos_, snap_slot)) {
                    throw std::runtime_error("GPU1 sibling-tree compact_kv failed");
                }
            }
            if (kept < S[size_t(idx)].wlen) {
                e1->on_keep_truncate(e1->pos_ + kept, kept, S[size_t(idx)].wlen);
            }
        } else if (kept < S[size_t(idx)].wlen) {
            if (e1->rec_n_ > 0 && S[size_t(idx)].snap1) {
                const float* snap_src = S[size_t(idx)].snap1 + size_t(kept - 1) * size_t(e1->rec_n_);
                if (use_pingpong && S[size_t(idx)].wlen <= 2) {
                    S[size_t(idx)].parity1 ^= 1u;
                } else if (defer_state) {
                    defer_state->dst = e1->state_;
                    defer_state->src = snap_src;
                    defer_state->bytes = size_t(e1->rec_n_) * sizeof(float);
                } else {
                    bgen_check_cuda(cudaMemcpyAsync(e1->state_, snap_src, size_t(e1->rec_n_) * sizeof(float),
                                                    cudaMemcpyDeviceToDevice, st1), "restore GPU1 snapshot");
                }
            }
            e1->on_keep_truncate(e1->pos_ + kept, kept, S[size_t(idx)].wlen);
        }
        if (e1->draft_) {
            const int first = (e1->ahead_pos_ == e1->pos_ && S[size_t(idx)].toks[0] == e1->ahead_tok_) ? 1 : 0;
            if (S[size_t(idx)].is_sibling_tree && kept == 2 && S[size_t(idx)].last_hit_branch >= 2 && q4_1) {
                const int hb = S[size_t(idx)].last_hit_branch;
                const size_t dh = size_t(q4_1->hc_dim_);
                gm::musa_launch_copy_f32_vec4_bar_safe(
                    e1->hn_ + 2u * dh,
                    e1->hn_ + size_t(1 + hb) * dh,
                    int(dh), st1);
                int32_t sib_toks[2] = {S[size_t(idx)].toks[0], S[size_t(idx)].toks[hb]};
                e1->draft_rows(sib_toks, first, kept);
            } else {
                e1->draft_rows(S[size_t(idx)].toks, first, kept);
            }
        }
        e1->on_keep(e1->pos_, kept);
        e1->on_after_keep(e1->pos_ + kept);
        e1->pos_ += kept;
        e1->ahead_pos_ = -1;
        e1->stats_.tokens += kept;
        e1->win_ = 0;
    };

    // Wave CDM-13A + X13-A: Per-slot CPU SuffixDrafter history (strictly zero allocation/cost when disabled or --lookup 0).
    const bool b2_hybrid_suffix_on = b2_hybrid_ready && b2_suffix_mtp_env && (b2_lookup_val > 0);
    const bool b2_hist_on = b2_suffix_mtp_ready || b2_hybrid_suffix_on;
    std::array<std::optional<herd::batch_copy::History>, 2> b2_hist{};
    if (b2_hist_on) {
        const int min_match = std::max(b2_lookup_val, b2_suffix_min_match_env);
        const size_t ctx_lim = size_t(std::max<int64_t>(e0.max_context(), 64));
        for (int idx = 0; idx < 2; ++idx) {
            b2_hist[size_t(idx)].emplace(min_match, 64, ctx_lim);
            const auto& held = slots[S[size_t(idx)].b].held;
            if (!held.empty()) {
                b2_hist[size_t(idx)]->append(held.data(), held.size());
            }
        }
    }
    auto sync_suffix_hist = [&](int idx) {
        if (!b2_hist_on || idx < 0 || idx >= 2 || !b2_hist[size_t(idx)]) return;
        const auto& held = slots[S[size_t(idx)].b].held;
        auto& h = *b2_hist[size_t(idx)];
        if (h.size() > held.size()) h.reset();
        if (h.size() < held.size()) {
            h.append(held.data() + h.size(), held.size() - h.size());
        }
    };
    auto can_guess_k = [&](const SymSlotLayout& sl, int seq, int64_t pos, int k) noexcept -> bool {
        return sl.active && !sl.stop &&
               (sl.produced + k < sl.max_new) &&
               (static_cast<long long>(sl.held.size()) + k + 2 <= e0.max_context()) &&
               (pos + k + 1 <= e0.opt_.max_context) &&
               (pos + k + 1 <= e1->opt_.max_context) &&
               !seq_has_image(seq, pos + k);
    };
    auto extend_with_suffix = [&](int idx, int64_t pos_base, int32_t g_next) -> int {
        if (!b2_suffix_mtp_ready || idx < 0 || idx >= 2 || !b2_hist[size_t(idx)]) return 0;
        if (b2_suffix_gate_env && S[size_t(idx)].suffix_cooldown > 0) {
            --S[size_t(idx)].suffix_cooldown;
            return 0;
        }
        if (g_next < 0 || g_next >= e0.n_vocab_ || is_eos_fn(session, g_next)) return 0;
        const SymSlotLayout& sl_cur = slots[S[size_t(idx)].b];
        if (sl_cur.next < 0 || sl_cur.next >= e0.n_vocab_ || is_eos_fn(session, sl_cur.next)) return 0;
        const int seq = S[size_t(idx)].seq;
        int allow_extra = 0;
        for (int extra_i = 1; extra_i <= b2_suffix_max_extra; ++extra_i) {
            if (!can_guess_k(sl_cur, seq, pos_base, 1 + extra_i)) break;
            allow_extra = extra_i;
        }
        if (allow_extra <= 0) return 0;
        sync_suffix_hist(idx);
        const int32_t anchor[2] = {sl_cur.next, g_next};
        int32_t extra[2] = {0, 0};
        const int n_ext = b2_hist[size_t(idx)]->propose_after(anchor, 2, allow_extra, extra);
        int valid = 0;
        for (int j = 0; j < n_ext && j < allow_extra; ++j) {
            if (extra[j] < 0 || extra[j] >= e0.n_vocab_ || is_eos_fn(session, extra[j])) break;
            S[size_t(idx)].toks[2 + valid] = extra[j];
            ++valid;
        }
        return valid;
    };
    // Wave X13-A: Hybrid multi-step suffix continuation using the FULL uncommitted MTP tail toks[0..base_len-1].
    auto extend_with_suffix_hybrid = [&](int idx, int64_t pos_base, int base_len, int target_max_wlen) -> int {
        if (!b2_hybrid_suffix_on || idx < 0 || idx >= 2 || !b2_hist[size_t(idx)]) return 0;
        if (base_len < 2 || base_len >= target_max_wlen || target_max_wlen > 8) return 0;
        if (b2_suffix_gate_env && S[size_t(idx)].suffix_cooldown > 0) {
            --S[size_t(idx)].suffix_cooldown;
            return 0;
        }
        for (int i = 0; i < base_len; ++i) {
            const int32_t tk = S[size_t(idx)].toks[i];
            if (tk < 0 || tk >= e0.n_vocab_ || is_eos_fn(session, tk)) return 0;
        }
        const SymSlotLayout& sl_cur = slots[S[size_t(idx)].b];
        const int seq = S[size_t(idx)].seq;
        const int max_extra = std::min(6, target_max_wlen - base_len);
        int allow_extra = 0;
        for (int extra_i = 1; extra_i <= max_extra; ++extra_i) {
            if (!can_guess_k(sl_cur, seq, pos_base, (base_len - 1) + extra_i)) break;
            allow_extra = extra_i;
        }
        if (allow_extra <= 0) return 0;
        sync_suffix_hist(idx);
        int32_t extra[6] = {0, 0, 0, 0, 0, 0};
        const int n_ext = b2_hist[size_t(idx)]->propose_after(S[size_t(idx)].toks, base_len, allow_extra, extra);
        int valid = 0;
        for (int j = 0; j < n_ext && j < allow_extra; ++j) {
            if (extra[j] < 0 || extra[j] >= e0.n_vocab_ || is_eos_fn(session, extra[j])) break;
            S[size_t(idx)].toks[base_len + valid] = extra[j];
            ++valid;
        }
        return valid;
    };

// === HERD_MUSA_MTP_TOP2_TREE / HERD_MUSA_B2_SUFFIX_MTP / HERD_MUSA_B2_WLEN3 (emit_mtp_slot) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:24182) ===
        if (slot_st.is_sibling_tree) {
            ++slot_st.sib_total;
            for (int r = 1; r < slot_st.wlen; ++r) {
                if (!alive) break;
                if (t == slot_st.toks[r]) {
                    slot_st.last_hit_branch = r;
                    sl.held.push_back(t);
                    out_kept = 2;
                    t = e1->h_picks_[r].token;
                    alive = record_one(t);
                    break;
                }
            }
            if (slot_st.last_hit_branch >= 0 && slot_st.last_hit_branch < 4) {
                ++slot_st.sib_hit[slot_st.last_hit_branch];
            }
        } else {
            for (int wi = 1; wi < slot_st.wlen; ++wi) {
                if (!alive || t != slot_st.toks[wi]) break;
                sl.held.push_back(t);
                out_kept = wi + 1;
                t = e1->h_picks_[wi].token;
                alive = record_one(t);
            }
        }
        sl.next = t;
        sync_suffix_hist(idx);
        prof.record_window(slot_st.wlen, out_kept);
        prof.record_beat();
        // Wave CDM-13A + X13-A: Per-slot conditional suffix acceptance EMA + bounded cooldown gate.
        const int suf_base = b2_hybrid_ready ? std::max(2, slot_st.mtp_wlen) : 2;
        if ((b2_suffix_mtp_ready || b2_hybrid_suffix_on) && b2_suffix_gate_env && slot_st.wlen > suf_base) {
            const int suf_off = slot_st.wlen - suf_base;
            const int suf_acc = std::max(0, out_kept - suf_base);
            if (suf_acc > 0) {
                const float obs = float(suf_acc) / float(suf_off);
                slot_st.suffix_ema = std::max(0.70f, 0.65f * slot_st.suffix_ema + 0.35f * obs);
                slot_st.suffix_miss_streak = 0;
                slot_st.suffix_cooldown = 0;
            } else {
                slot_st.suffix_ema = 0.65f * slot_st.suffix_ema;
                ++slot_st.suffix_miss_streak;
                if (slot_st.suffix_miss_streak >= 2 || slot_st.suffix_ema < 0.35f) {
                    slot_st.suffix_cooldown = std::min(4 * slot_st.suffix_miss_streak, 8);
                }
            }
        }
        // Wave M10-F: Update per-slot single-step accept rate EMA with hysteresis [0.52, 0.62].
        if (b2_wlen3_ready && slot_st.wlen >= 2) {
            slot_st.ema_acc = 0.75f * slot_st.ema_acc + 0.25f * ((out_kept >= 2) ? 1.0f : 0.0f);
            if (slot_st.wlen >= 3 && out_kept >= 2) {
                slot_st.ema_acc = 0.75f * slot_st.ema_acc + 0.25f * ((out_kept >= 3) ? 1.0f : 0.0f);
            }
            if (b2_wlen3_mode >= 2) {
                slot_st.use_wlen3 = true;
            } else if (!slot_st.use_wlen3 && slot_st.ema_acc >= 0.62f) {
                slot_st.use_wlen3 = true;
            } else if (slot_st.use_wlen3 && slot_st.ema_acc < 0.52f) {
                slot_st.use_wlen3 = false;
            }
        }

// === HERD_MUSA_B2_GPU0_DRAFT / HERD_MUSA_B2_SUFFIX_MTP (prime loop) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:24249) ===
        // Wave CDM-11: Entry sync e1 -> GPU0 e_dr0 for both active slots (blk.40 KV [0..pos) + hn_[0]).
        if (use_gpu0_draft) {
            bool sync_ok = true;
            for (int idx = 0; idx < N; ++idx) {
                cudaSetDevice(1);
                e1->hold(S[size_t(idx)].seq);
                dr0_pos_enter[idx] = e1->pos_;
                if (!sync_blk40_kv_and_hn(q4_1, q4_dr0, S[size_t(idx)].seq, 0, dr0_pos_enter[idx])) {
                    sync_ok = false;
                    break;
                }
            }
            if (!sync_ok) {
                use_gpu0_draft = false;
            }
        }

        // Prime: draft initial guesses for all N slots (on GPU0 e_dr0 when use_gpu0_draft, else GPU1).
        std::vector<uint8_t> dr_ok(size_t(N), 0);
        if (use_gpu0_draft) {
            try {
                cudaSetDevice(0);
                q4_dr0->end_read();
                bool any_dr = false;
                for (int idx = 0; idx < N; ++idx) {
                    dr_ok[size_t(idx)] = launch_dr0_slot_step0(idx, idx, idx & 1, nullptr) ? 1u : 0u;
                    any_dr = any_dr || (dr_ok[size_t(idx)] != 0u);
                }
                if (any_dr) bgen_check_cuda(cudaStreamSynchronize(st_dr0), "finish GPU0 draft prime");
                for (int idx = 0; idx < N; ++idx) {
                    const int32_t g = dr_ok[size_t(idx)] ? q4_dr0->h_picks_[idx].token : -1;
                    S[size_t(idx)].toks[0] = slots[S[size_t(idx)].b].next;
                    S[size_t(idx)].toks[1] = (g >= 0) ? g : 0;
                    S[size_t(idx)].wlen = (g >= 0) ? 2 : 1;
                }
            } catch (const std::exception& err) {
                std::fprintf(stderr,
                             "[herd-sym-pp] GPU0 draft prime failed (%s); falling back to GPU1 draft safely\n",
                             err.what());
                (void)cudaSetDevice(0);
                (void)cudaStreamSynchronize(st_dr0);
                (void)cudaGetLastError();
                use_gpu0_draft = false;
            }
        }
        if (!use_gpu0_draft) {
            cudaSetDevice(1);
            e1->end_read();
            const int prime_chunk = std::max(1, std::min(2, e1->wlogits_rows_));
            for (int base = 0; base < N; base += prime_chunk) {
                const int end = std::min(N, base + prime_chunk);
                bool any_dr = false;
                for (int idx = base; idx < end; ++idx) {
                    const int off = idx - base;
                    dr_ok[size_t(idx)] = launch_draft_slot(idx, off, off & 1, nullptr) ? 1u : 0u;
                    any_dr = any_dr || (dr_ok[size_t(idx)] != 0u);
                }
                if (any_dr) bgen_check_cuda(cudaStreamSynchronize(st1), "finish native draft prime");
                for (int idx = base; idx < end; ++idx) {
                    const int off = idx - base;
                    const int32_t g = dr_ok[size_t(idx)] ? e1->h_picks_[off].token : -1;
                    S[size_t(idx)].toks[0] = slots[S[size_t(idx)].b].next;
                    S[size_t(idx)].toks[1] = (g >= 0) ? g : 0;
                    S[size_t(idx)].toks[2] = 0;
                    S[size_t(idx)].toks[3] = 0;
                    int wlen = (g >= 0) ? 2 : 1;
                    S[size_t(idx)].mtp_wlen = wlen;
                    for (int wi = 2; wi < 8; ++wi) S[size_t(idx)].toks[wi] = 0;
                    if (g >= 0) {
                        const int s = S[size_t(idx)].seq;
                        const int64_t pos_base = (s == e0.bound_) ? e0.pos_ : e0.seqs_[size_t(s)].pos;
                        if (b2_hybrid_suffix_on) {
                            wlen += extend_with_suffix_hybrid(idx, pos_base, 2, b2_hybrid_max_wlen);
                        } else if (b2_suffix_mtp_ready) {
                            wlen += extend_with_suffix(idx, pos_base, g);
                        }
                    }
                    S[size_t(idx)].wlen = wlen;
                }
            }
        }

        // Prime Beat 0: GPU0 runs S[0](mb=0) -> GPU1 runs S[0](mb=0) CONCURRENTLY with GPU0 running S[1](mb=1)!
        cudaSetDevice(0);
        e0.hold(S[0].seq);
        {
            auto pp0 = arm_pp0(0);
            if (!stage0_with_profile([&] {
                    return sym_pp_window_stage0(&e0, S[0].toks, S[0].wlen, nullptr, 0, -1, pp0_snap(0), pp0_key(0));
                })) {
                return false;
            }
        }
        cudaSetDevice(1);
        e1->hold(S[0].seq);
        if (!stage1_with_profile(0, 0, [&] {
                return sym_pp_window_stage1(e1, S[0].toks, S[0].wlen, /*picks=*/true, 0, 0, pp1_snap(0), pp1_key(0),
                                            /*split_lmhead=*/false,
                                            /*push_hn_slot=*/use_gpu0_draft ? 0 : -1,
                                            /*prev_hn_slot=*/-1);
            })) {
            // The first snapshot is after row 0. GPU0 cannot repeat this window.
            throw std::runtime_error("submit initial GPU1 verification after GPU0 window");
        }
        prof.trace_event("prime_submitted", 0);
        cudaSetDevice(0);
        e0.hold(S[1].seq);
        auto pp0_s1 = arm_pp0(1);
        const bool prime_s1_ok = stage0_with_profile([&] {
            return sym_pp_window_stage0(&e0, S[1].toks, S[1].wlen, nullptr, 1, 0, pp0_snap(1), pp0_key(1));
        });
        pp0_s1.disarm();
        if (!prime_s1_ok) {
            bgen_check_cuda(cudaSetDevice(1), "select first verification device");
            bgen_check_cuda(cudaStreamSynchronize(st1), "finish first GPU1 verification");
            prof.verification_complete(true, 0);
            int k0 = 1;
            emit_mtp_slot(0, k0);
            if (use_gpu0_draft) {
                keep_gpu1_main_only(0, k0);
                keep_gpu0(0, k0);
                bgen_check_cuda(cudaEventRecord(ev_st0_done, st0), "record prime early st0 done");
                gm::sym_pp_wait_hn_dma_done(0);
                cudaSetDevice(0);
                q4_dr0->hold(S[0].seq);
                bgen_check_cuda(cudaStreamWaitEvent(st_dr0, ev_st0_done, 0), "serialize prime early dr0");
                const size_t dh = size_t(q4_dr0->hc_dim_);
                if (!gm::sym_pp_recv_hn_on_gpu0_async(0, q4_dr0->hn_ + dh,
                                                      size_t(S[0].wlen) * dh * sizeof(float), st_dr0)) {
                    throw std::runtime_error("prime early recv_hn_on_gpu0 failed");
                }
                keep_dr0(0, k0);
                bgen_check_cuda(cudaStreamSynchronize(st_dr0), "drain prime early dr0");
                for (int idx = 0; idx < N; ++idx) {
                    cudaSetDevice(0);
                    q4_dr0->hold(S[size_t(idx)].seq);
                    const int64_t p_end = q4_dr0->pos_;
                    if (!sync_blk40_kv_and_hn(q4_dr0, q4_1, S[size_t(idx)].seq, dr0_pos_enter[idx], p_end)) {
                        throw std::runtime_error("prime early sync_blk40_kv_and_hn back to e1 failed");
                    }
                }
            } else {
                keep_gpu1(0, k0);
                keep_gpu0(0, k0);
            }
            finish_profile();
            return true;
        }

// === HERD_MUSA_B2_GPU0_DRAFT / HERD_MUSA_B2_WLEN3 / HERD_MUSA_B2_HYBRID_MAX_WLEN / HERD_MUSA_B2_SPLIT_DRAFT / HERD_MUSA_MTP_CONF_MIN_PROB / HERD_MUSA_CDM_COPY_OVERLAP (N==2 steady loop) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:24438) ===
            if (N == 2 && use_gpu0_draft) {
                e1->hold(S[size_t(cur)].seq);
                const int64_t pos_old = e1->pos_;
                const int64_t pos_after = pos_old + kept_cur;
                const bool cur_alive = sl_cur.active && !sl_cur.stop &&
                                       (pos_after + 1 <= e1->opt_.max_context) && !e1->image_at(pos_after);
                const bool want_next_cur = (beat + 1 < max_beats) && cur_alive;

                // 1) GPU1 ZERO-BUBBLE FAST PATH: main-only keep(cur) + IMMEDIATELY launch stage1(nxt)!
                //    Zero blk.40 work on GPU1 -> GPU1 stays 100% saturated on trunk layers!
                keep_gpu1_main_only(cur, kept_cur);
                cudaSetDevice(1);
                e1->hold(S[size_t(nxt)].seq);
                const bool st1_nxt_ok = stage1_with_profile(nxt, mb_nxt, [&] {
                    return sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen,
                                                /*picks=*/true, mb_nxt, 0, pp1_snap(nxt),
                                                pp1_key(nxt), /*split_lmhead=*/false,
                                                /*push_hn_slot=*/mb_nxt, /*prev_hn_slot=*/mb_cur,
                                                S[size_t(nxt)].is_sibling_tree);
                });

                // 2) GPU0 SAME-CARD SERIALIZED PIPELINE (overlapped 100% behind GPU1 stage1(nxt)!):
                //    keep_gpu0(cur) --ev_st0_done--> recv_hn(mb_cur) + e_dr0 DRW2/DRFT --ev_dr0--> stage0(cur)!
                keep_gpu0(cur, kept_cur);
                cudaSetDevice(0);
                bgen_check_cuda(cudaEventRecord(ev_st0_done, st0), "record GPU0 keep0 done");

                // Flush stdout & CPU-preload stage0 row0 while GPU1 stage1(nxt) and GPU0 keep0 are running.
                flush_emitted_tokens(pending_emit);
                const bool row0_preloaded =
                    want_next_cur ? sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur) : false;

                q4_dr0->hold(S[size_t(cur)].seq);
                bgen_check_cuda(cudaStreamWaitEvent(st_dr0, ev_st0_done, 0), "serialize GPU0 e_dr0 after keep0");
                const size_t dh = size_t(q4_dr0->hc_dim_);
                if (!gm::sym_pp_recv_hn_on_gpu0_async(mb_cur, q4_dr0->hn_ + dh,
                                                      size_t(S[size_t(cur)].wlen) * dh * sizeof(float), st_dr0)) {
                    throw std::runtime_error("musa_sym_pp_bgen_mtp_tiktok: recv_hn_on_gpu0 failed");
                }
                if (S[size_t(cur)].is_sibling_tree && kept_cur == 2 && S[size_t(cur)].last_hit_branch >= 2) {
                    const int hb = S[size_t(cur)].last_hit_branch;
                    gm::musa_launch_copy_f32_vec4_bar_safe(
                        q4_dr0->hn_ + 2u * dh,
                        q4_dr0->hn_ + size_t(1 + hb) * dh,
                        int(dh), st_dr0);
                    S[size_t(cur)].toks[1] = S[size_t(cur)].toks[hb];
                }
                dr0_drw2_dirty[cur] = false;

                bool drw2_ok = false;
                bool dr0_fused_2step_ok = false;
                bool dr0_fused_3step_ok = false;
                bool has_dr = false;
                int32_t g_next = -1;
                int32_t g_next2 = -1;
                int32_t g_next3 = -1;
                const bool want_wlen4_cur = b2_wlen4_ready && want_next_cur &&
                                            can_guess_k(sl_cur, S[size_t(cur)].seq, pos_after, 3);
                const bool want_wlen3_cur = b2_wlen3_ready && want_next_cur &&
                                            S[size_t(cur)].use_wlen3 && can_guess_step2(sl_cur, pos_after);
                if (want_wlen4_cur) {
                    const bool try_drw2s3 =
                        (dr0_dst + 2 == kDr2Dst) &&
                        (kept_cur == 2 && (S[size_t(cur)].wlen == 2 || (!S[size_t(cur)].parity1 && S[size_t(cur)].wlen > 2))) &&
                        q4_dr0->draft_ && (q4_dr0->ahead_pos_ == pos_old) &&
                        (S[size_t(cur)].toks[0] == q4_dr0->ahead_tok_);
                    if (try_drw2s3) {
                        if (kept_cur == 2) {
                            drw2_ok = sym_pp_draft_rows1_3step_dev_embed_argmax(
                                q4_dr0, S[size_t(cur)].toks[1], sl_cur.next,
                                q4_dr0->d_picks_ + dr0_dst, q4_dr0->h_picks_ + dr0_dst, dr0_dst, mb_cur);
                        }
                        if (drw2_ok) {
                            prof.record_draft(bp::Draft::drw2);
                            q4_dr0->pos_ = pos_old + kept_cur;
                            // Critical invariant: ONLY step0 commits exact hn_ at pos_old+2; NEVER step1/2!
                            q4_dr0->ahead_pos_ = pos_old + 2;
                            q4_dr0->ahead_tok_ = sl_cur.next;
                            q4_dr0->win_ = 0;
                            dr0_drw2_dirty[cur] = true;
                            bgen_check_cuda(cudaEventRecord(ev_dr0, st_dr0), "record GPU0 DRW2S3 completion");
                            dr0_fused_3step_ok = true;
                            has_dr = true;
                        }
                    }
                    if (!dr0_fused_3step_ok) {
                        keep_dr0(cur, kept_cur);
                        if (dr0_dst + 2 == kDr2Dst) {
                            dr0_fused_3step_ok = sym_pp_draft_3step_dev_embed_argmax(
                                q4_dr0, sl_cur.next, q4_dr0->d_picks_ + dr0_dst, q4_dr0->h_picks_ + dr0_dst,
                                dr0_dst, mb_cur);
                            if (dr0_fused_3step_ok) {
                                prof.record_draft(bp::Draft::fallback);
                                q4_dr0->ahead_pos_ = q4_dr0->pos_;
                                q4_dr0->ahead_tok_ = sl_cur.next;
                                bgen_check_cuda(cudaEventRecord(ev_dr0, st_dr0), "record GPU0 DRFT3 completion");
                                has_dr = true;
                            }
                        }
                        if (!dr0_fused_3step_ok && (dr0_dst + 1 == kDr1Dst)) {
                            dr0_fused_2step_ok = sym_pp_draft_2step_dev_embed_argmax(
                                q4_dr0, sl_cur.next, q4_dr0->d_picks_ + dr0_dst, q4_dr0->h_picks_ + dr0_dst,
                                dr0_dst, mb_cur);
                            if (dr0_fused_2step_ok) {
                                prof.record_draft(bp::Draft::fallback);
                                q4_dr0->ahead_pos_ = q4_dr0->pos_;
                                q4_dr0->ahead_tok_ = sl_cur.next;
                                bgen_check_cuda(cudaEventRecord(ev_dr0, st_dr0), "record GPU0 DRFT2 completion");
                                has_dr = true;
                            }
                        }
                        if (!dr0_fused_3step_ok && !dr0_fused_2step_ok) {
                            has_dr = launch_dr0_slot_step0(cur, dr0_dst, mb_cur, ev_dr0);
                            if (!has_dr) {
                                bgen_check_cuda(cudaEventRecord(ev_dr0, st_dr0), "record GPU0 keep_dr0 completion");
                            }
                        }
                    }
                } else if (want_wlen3_cur) {
                    const bool try_drw2s2 =
                        (dr0_dst + 1 == kDr1Dst) &&
                        ((kept_cur == 2 && (S[size_t(cur)].wlen == 2 || (!S[size_t(cur)].parity1 && S[size_t(cur)].wlen > 2))) ||
                         (kept_cur == 3 && (S[size_t(cur)].wlen == 3 || (!S[size_t(cur)].parity1 && S[size_t(cur)].wlen > 3))) ||
                         (kept_cur == 4 && (S[size_t(cur)].wlen == 4 || (!S[size_t(cur)].parity1 && S[size_t(cur)].wlen > 4)))) &&
                        q4_dr0->draft_ && (q4_dr0->ahead_pos_ == pos_old) &&
                        (S[size_t(cur)].toks[0] == q4_dr0->ahead_tok_);
                    if (try_drw2s2) {
                        if (kept_cur == 2) {
                            drw2_ok = sym_pp_draft_rows1_2step_dev_embed_argmax(
                                q4_dr0, S[size_t(cur)].toks[1], sl_cur.next,
                                q4_dr0->d_picks_ + dr0_dst, q4_dr0->h_picks_ + dr0_dst, dr0_dst, mb_cur);
                        } else if (kept_cur == 3) {
                            drw2_ok = sym_pp_draft_rows2_2step_dev_embed_argmax(
                                q4_dr0, S[size_t(cur)].toks[1], S[size_t(cur)].toks[2], sl_cur.next,
                                q4_dr0->d_picks_ + dr0_dst, q4_dr0->h_picks_ + dr0_dst, dr0_dst, mb_cur);
                        } else if (kept_cur == 4) {
                            drw2_ok = sym_pp_draft_rows3_2step_dev_embed_argmax(
                                q4_dr0, S[size_t(cur)].toks[1], S[size_t(cur)].toks[2], S[size_t(cur)].toks[3], sl_cur.next,
                                q4_dr0->d_picks_ + dr0_dst, q4_dr0->h_picks_ + dr0_dst, dr0_dst, mb_cur);
                        }
                        if (drw2_ok) {
                            prof.record_draft(bp::Draft::drw2);
                            q4_dr0->pos_ = pos_old + kept_cur;
                            if (kept_cur == 2) {
                                q4_dr0->ahead_pos_ = pos_old + 2;
                            } else {
                                q4_dr0->ahead_pos_ = q4_dr0->pos_;
                            }
                            q4_dr0->ahead_tok_ = sl_cur.next;
                            q4_dr0->win_ = 0;
                            dr0_drw2_dirty[cur] = true;
                            bgen_check_cuda(cudaEventRecord(ev_dr0, st_dr0), "record GPU0 DRW2S2 completion");
                            dr0_fused_2step_ok = true;
                            has_dr = true;
                        }
                    }
                    if (!dr0_fused_2step_ok) {
                        keep_dr0(cur, kept_cur);
                        if (dr0_dst + 1 == kDr1Dst) {
                            dr0_fused_2step_ok = sym_pp_draft_2step_dev_embed_argmax(
                                q4_dr0, sl_cur.next, q4_dr0->d_picks_ + dr0_dst, q4_dr0->h_picks_ + dr0_dst,
                                dr0_dst, mb_cur);
                            if (dr0_fused_2step_ok) {
                                prof.record_draft(bp::Draft::drft2);
                                q4_dr0->ahead_pos_ = q4_dr0->pos_;
                                q4_dr0->ahead_tok_ = sl_cur.next;
                                bgen_check_cuda(cudaEventRecord(ev_dr0, st_dr0), "record GPU0 DRFT2 completion");
                                has_dr = true;
                            }
                        }
                        if (!dr0_fused_2step_ok) {
                            has_dr = launch_dr0_slot_step0(cur, dr0_dst, mb_cur, ev_dr0);
                            if (!has_dr) {
                                bgen_check_cuda(cudaEventRecord(ev_dr0, st_dr0), "record GPU0 keep_dr0 completion");
                            }
                        }
                    }
                } else {
                    const bool try_drw2 = want_next_cur && kept_cur == 2 &&
                                          (S[size_t(cur)].wlen == 2 || S[size_t(cur)].is_sibling_tree) &&
                                          (q4_dr0->ahead_pos_ == pos_old) &&
                                          (S[size_t(cur)].toks[0] == q4_dr0->ahead_tok_) &&
                                          can_guess_next(sl_cur, pos_old + 2);
                    if (try_drw2) {
                        drw2_ok = sym_pp_draft_rows1_step0_fused_argmax(
                            q4_dr0, S[size_t(cur)].toks[1], sl_cur.next,
                            q4_dr0->d_picks_ + dr0_dst, q4_dr0->h_picks_ + dr0_dst, dr0_dst, mb_cur,
                            /*split_blocks=*/0, /*need_own=*/false);
                        if (drw2_ok) {
                            prof.record_draft(bp::Draft::drw2);
                            q4_dr0->pos_ = pos_old + 2;
                            q4_dr0->ahead_pos_ = pos_old + 2;
                            q4_dr0->ahead_tok_ = sl_cur.next;
                            q4_dr0->win_ = 0;
                            dr0_drw2_dirty[cur] = true;
                            bgen_check_cuda(cudaEventRecord(ev_dr0, st_dr0), "record GPU0 DRW2 completion");
                            has_dr = true;
                        }
                    }
                    if (!drw2_ok) {
                        keep_dr0(cur, kept_cur);
                        if (want_next_cur) {
                            has_dr = launch_dr0_slot_step0(cur, dr0_dst, mb_cur, ev_dr0);
                        }
                        if (!has_dr) {
                            bgen_check_cuda(cudaEventRecord(ev_dr0, st_dr0), "record GPU0 keep_dr0 completion");
                        }
                    }
                }

                S[size_t(cur)].diag_has_top4 = false;
                if (has_dr || want_next_cur) {
                    cudaSetDevice(0);
                    const auto rc = prof.host(bp::Host::wait_dr, [&] { return cudaEventSynchronize(ev_dr0); });
                    bgen_check_cuda(rc, "wait for GPU0 draft pick");
                    if (has_dr) {
                        g_next = q4_dr0->h_picks_[dr0_dst].token;
#if defined(__MUSA_BUILD__)
                        if ((b2_top2_tree_ready || musa_mtp_topk_diag_enabled()) && g_next >= 0) {
                            int32_t* h_top4 = nullptr;
                            if (musa_mtp_topk_diag_buffers(0, nullptr, &h_top4) && h_top4) {
                                for (int k = 0; k < 4; ++k) S[size_t(cur)].diag_top4[k] = h_top4[k];
                                S[size_t(cur)].diag_has_top4 = true;
                            }
                        }
#endif
                        if ((want_wlen3_cur || want_wlen4_cur) && (dr0_fused_2step_ok || dr0_fused_3step_ok) &&
                            (dr0_dst + 1 == kDr1Dst)) {
                            g_next2 = q4_dr0->h_picks_[kDr1Dst].token;
                        }
                        if (want_wlen4_cur && dr0_fused_3step_ok && (dr0_dst + 2 == kDr2Dst)) {
                            g_next3 = q4_dr0->h_picks_[kDr2Dst].token;
                        }
                    }
                }

                ++rounds_done;

                if (!st1_nxt_ok) {
                    cudaSetDevice(1); (void)cudaStreamSynchronize(st1);
                    cudaSetDevice(0); (void)cudaStreamSynchronize(st_dr0);
                    cudaSetDevice(0); (void)cudaStreamSynchronize(st0);
                    throw std::runtime_error("musa_sym_pp_bgen_mtp_tiktok: GPU1 stage1 failed (gpu0_draft)");
                }
                if (!want_next_cur) break;

                S[size_t(cur)].toks[0] = sl_cur.next;
                S[size_t(cur)].toks[1] = (g_next >= 0) ? g_next : 0;
                S[size_t(cur)].toks[2] = (g_next >= 0 && g_next2 >= 0) ? g_next2 : 0;
                S[size_t(cur)].toks[3] = (g_next >= 0 && g_next2 >= 0 && g_next3 >= 0) ? g_next3 : 0;
                S[size_t(cur)].wlen = (g_next >= 0) ? ((g_next2 >= 0) ? ((g_next3 >= 0) ? 4 : 3) : 2) : 1;
                S[size_t(cur)].is_sibling_tree = false;
                if (b2_top2_tree_ready && has_dr && g_next >= 0 && !want_wlen3_cur && !want_wlen4_cur &&
                    !seq_has_image(S[size_t(cur)].seq, pos_after) &&
                    !seq_has_image(S[size_t(cur)].seq, pos_after + 1) &&
                    S[size_t(cur)].diag_has_top4 && S[size_t(cur)].diag_top4[0] == g_next) {
                    const int32_t c1 = S[size_t(cur)].diag_top4[1];
                    const bool c1_ok = (c1 >= 0 && c1 < e0.n_vocab_ && c1 != g_next);
                    if (c1_ok && pos_after + 3 <= e0.opt_.max_context) {
                        S[size_t(cur)].toks[2] = c1;
                        S[size_t(cur)].wlen = 3;
                        S[size_t(cur)].is_sibling_tree = true;
                        if (b2_top2_tree_mode == 2 && pos_after + 4 <= e0.opt_.max_context) {
                            const int32_t c2 = S[size_t(cur)].diag_top4[2];
                            if (c2 >= 0 && c2 < e0.n_vocab_ && c2 != g_next && c2 != c1) {
                                S[size_t(cur)].toks[3] = c2;
                                S[size_t(cur)].wlen = 4;
                            }
                        }
                    }
                }
                const bool r34_skip_reconcile =
                    musa_gdn_r34_snaps_enabled() && !S[size_t(cur)].is_sibling_tree &&
                    (S[size_t(cur)].wlen == 3 || S[size_t(cur)].wlen == 4);
                if (use_pingpong && !r34_skip_reconcile && S[size_t(cur)].wlen > 2 &&
                    (S[size_t(cur)].parity0 || S[size_t(cur)].parity1)) {
                    reconcile_pingpong_to_bank0(cur);
                }

                cudaSetDevice(0);
                e0.hold(S[size_t(cur)].seq);
                bgen_check_cuda(cudaStreamWaitEvent(st0, ev_dr0, 0), "serialize GPU0 stage0 after e_dr0");
                {
                    auto pp0 = arm_pp0(cur);
                    bool st0_ok = stage0_with_profile([&] {
                        return sym_pp_window_stage0(&e0, S[size_t(cur)].toks, S[size_t(cur)].wlen, nullptr,
                                                    mb_cur, mb_nxt, pp0_snap(cur), pp0_key(cur),
                                                    row0_preloaded, S[size_t(cur)].is_sibling_tree);
                    });
                    if (!st0_ok && S[size_t(cur)].is_sibling_tree) {
                        S[size_t(cur)].is_sibling_tree = false;
                        S[size_t(cur)].wlen = 2;
                        S[size_t(cur)].toks[2] = 0;
                        S[size_t(cur)].toks[3] = 0;
                        st0_ok = stage0_with_profile([&] {
                            return sym_pp_window_stage0(&e0, S[size_t(cur)].toks, S[size_t(cur)].wlen, nullptr,
                                                        mb_cur, mb_nxt, pp0_snap(cur), pp0_key(cur),
                                                        row0_preloaded, /*sibling_tree=*/false);
                        });
                    }
                    if (!st0_ok) {
                        break; // Drain in-flight nxt cleanly below!
                    }
                }
                cur = nxt;
                nxt = nxt2;
                std::swap(mb_cur, mb_nxt);
            } else if (N == 2) {
                e1->hold(S[size_t(cur)].seq);
                const int64_t pos_old = e1->pos_;
                const int64_t pos_after = pos_old + kept_cur;
                const bool cur_alive = sl_cur.active && !sl_cur.stop &&
                                       (pos_after + 1 <= e1->opt_.max_context) && !e1->image_at(pos_after);
                const bool want_next_cur = (beat + 1 < max_beats) && cur_alive;

                // Wave M4-C + Wave M10-A (M10-P2P-1): When opt-in split-draft is armed (b2_split_b > 0),
                // keep_gpu0(cur) runs before GPU0 split-lmhead; in the default path (b2_split_b == 0),
                // enqueue GPU1 DRW2/draft + stage1(nxt) FIRST (zero host cudaSetDevice bubble on GPU1!),
                // then immediately enqueue keep_gpu0(cur) BEFORE ev_dr sync so it still overlaps st1!
                bool keep0_done = false;
                if (b2_split_b > 0) {
                    keep_gpu0(cur, kept_cur);
                    keep0_done = true;
                }

                struct B2LmHeadWaitGuard {
                    bool armed = false;
                    void* st1 = nullptr;
                    ~B2LmHeadWaitGuard() {
#if defined(__MUSA_BUILD__)
                        if (armed) gm::sym_lmhead_abort_gpu0_wait(st1);
#else
                        (void)armed;
                        (void)st1;
#endif
                    }
                } wait_guard{false, st1};

#if defined(__MUSA_BUILD__)
                if (want_next_cur && b2_split_b > 0 && can_guess_next(sl_cur, pos_after)) {
                    wait_guard.armed = gm::sym_lmhead_launch_gpu0(1, dr, e1->output_.scale, st0, b2_split_b);
                }
#endif

                // Wave M6-B + Wave M10-F:
                //   - When want_wlen3_cur: run 2-step speculative draft (i=0 -> ev_dr -> g1 -> i=1 -> stage1(nxt) -> ev_dr -> g2)
                //     using disjoint pick slots dr0_dst=3, kDr1Dst=4 (stage1(nxt) owns [0..2]) and host_slot=mb_cur (stage1 owns mb_nxt).
                //   - Otherwise: keep the exact 0-overhead DRW2 / 1-step path (using dr0_dst = b2_wlen3_ready ? 3 : 2).
                bool drw2_ok = false;
                int drw2_kept = 0;
                bool st1_nxt_ok = true;
                bool row0_preloaded = false;
                int32_t g_next = -1;
                int32_t g_next2 = -1;
                int32_t g_next3 = -1;
                const bool want_hybrid_cur = b2_hybrid_ready && want_next_cur;
                const bool want_wlen3_cur = b2_wlen3_ready && want_next_cur &&
                                            S[size_t(cur)].use_wlen3 && can_guess_step2(sl_cur, pos_after);

                // Wave X41-D: Partial-truncation guard for DRW2* when kept_cur < S[cur].wlen (!use_pingpong).
                // blk.40 draft never reads main 13-layer GDN `e1->state_`, so we overlap `state_` D2D restore
                // on `st1_copy` with DRW2* and join before `stage1(nxt)`, plus call `on_keep_truncate` on commit.
                auto prepare_drw2_truncate = [&](int cur_idx, int kept,
                                                 DeferredStateRestore& defer_st1, bool& overlap_st1) {
                    defer_st1 = {};
                    overlap_st1 = false;
                    const bool is_sib = S[size_t(cur_idx)].is_sibling_tree;
                    const int snap_slot = is_sib ? S[size_t(cur_idx)].last_hit_branch : (kept - 1);
                    if (!is_sib && kept >= S[size_t(cur_idx)].wlen) return;
                    if (is_sib && snap_slot >= S[size_t(cur_idx)].wlen - 1) return;
                    if (e1->rec_n_ > 0 && S[size_t(cur_idx)].snap1) {
                        defer_st1.dst = e1->state_;
                        defer_st1.src = S[size_t(cur_idx)].snap1 + size_t(snap_slot) * size_t(e1->rec_n_);
                        defer_st1.bytes = size_t(e1->rec_n_) * sizeof(float);
                        overlap_st1 = (st1_copy && ev_pre_copy1 && ev_post_copy1);
                        if (overlap_st1) {
                            cudaSetDevice(1);
                            bgen_check_cuda(cudaEventRecord(ev_pre_copy1, st1), "record pre-copy1 (DRW2 truncate)");
                        }
                    }
                };
                auto launch_drw2_truncate_async = [&](int cur_idx, int kept,
                                                      const DeferredStateRestore& defer_st1, bool overlap_st1) {
                    const bool is_sib = S[size_t(cur_idx)].is_sibling_tree;
                    if (!is_sib && kept >= S[size_t(cur_idx)].wlen) return;
                    cudaSetDevice(1);
                    if (is_sib) {
                        const int snap_slot = S[size_t(cur_idx)].last_hit_branch;
                        if (snap_slot >= 1 && herd_q4_fp16_sibling_tree_compact_kv) {
                            if (!herd_q4_fp16_sibling_tree_compact_kv(e1, pos_old, snap_slot)) {
                                throw std::runtime_error("GPU1 DRW2 sibling-tree compact_kv failed");
                            }
                        }
                    }
                    if (kept < S[size_t(cur_idx)].wlen) {
                        e1->on_keep_truncate(pos_old + kept, kept, S[size_t(cur_idx)].wlen);
                    }
                    if (overlap_st1 && defer_st1.bytes > 0) {
                        bgen_check_cuda(cudaStreamWaitEvent(st1_copy, ev_pre_copy1, 0), "wait pre-copy1 (DRW2 truncate)");
                        bgen_check_cuda(cudaMemcpyAsync(defer_st1.dst, defer_st1.src, defer_st1.bytes,
                                                        cudaMemcpyDeviceToDevice, st1_copy),
                                        "async GPU1 state restore (DRW2 truncate)");
                        bgen_check_cuda(cudaEventRecord(ev_post_copy1, st1_copy), "record post-copy1 (DRW2 truncate)");
                    }
                };
                auto join_drw2_truncate = [&](const DeferredStateRestore& defer_st1, bool overlap_st1) {
                    if (defer_st1.bytes == 0) return;
                    cudaSetDevice(1);
                    if (overlap_st1) {
                        bgen_check_cuda(cudaStreamWaitEvent(st1, ev_post_copy1, 0),
                                        "join async GPU1 state restore (DRW2 truncate)");
                    } else {
                        bgen_check_cuda(cudaMemcpyAsync(defer_st1.dst, defer_st1.src, defer_st1.bytes,
                                                        cudaMemcpyDeviceToDevice, st1),
                                        "commit deferred GPU1 state (DRW2 truncate)");
                    }
                };

                if (want_hybrid_cur) {
                    // Wave X13-A: Dedicated B=2 Hybrid Multi-Step path (MTP K=1..3 + Suffix up to wlen=4..8).
                    // Strictly orthogonal to legacy !want_wlen3_cur and want_wlen3_cur paths.
                    if (wait_guard.armed) {
#if defined(__MUSA_BUILD__)
                        gm::sym_lmhead_abort_gpu0_wait(st1);
#endif
                        wait_guard.armed = false;
                    }
                    const int want_k =
                        (b2_hybrid_mtp_steps >= 3 && b2_hybrid_max_wlen >= 4 &&
                         can_guess_k(sl_cur, S[size_t(cur)].seq, pos_after, 3))
                            ? 3
                            : ((b2_hybrid_mtp_steps >= 2 && can_guess_step2(sl_cur, pos_after))
                                   ? 2
                                   : (can_guess_next(sl_cur, pos_after) ? 1 : 0));
                    const int hyb_dst_slot = b2_hybrid_max_wlen;
                    Likeliest* hyb_d0 = e1->d_picks_ + hyb_dst_slot;
                    Likeliest* hyb_h0 = e1->h_picks_ + hyb_dst_slot;

                    int fused_steps_ok = 0;
                    const bool try_hyb_drw2 =
                        (want_k >= 1) &&
                        ((kept_cur == 2 && (S[size_t(cur)].wlen == 2 || (!S[size_t(cur)].parity1 && S[size_t(cur)].wlen > 2))) ||
                         (kept_cur == 3 && want_k <= 2 &&
                          (S[size_t(cur)].wlen == 3 || (!S[size_t(cur)].parity1 && S[size_t(cur)].wlen > 3))) ||
                         (kept_cur == 4 && want_k == 2 &&
                          (S[size_t(cur)].wlen == 4 || (!S[size_t(cur)].parity1 && S[size_t(cur)].wlen > 4)))) &&
                        q4_1 && e1->draft_ && (e1->ahead_pos_ == pos_old) &&
                        (S[size_t(cur)].toks[0] == e1->ahead_tok_);
                    if (try_hyb_drw2) {
                        cudaSetDevice(1);
                        e1->hold(S[size_t(cur)].seq);
                        DeferredStateRestore drw2_defer_st1{};
                        bool drw2_overlap_st1 = false;
                        prepare_drw2_truncate(cur, kept_cur, drw2_defer_st1, drw2_overlap_st1);
                        if (kept_cur == 2) {
                            if (want_k == 3) {
                                drw2_ok = prof.gpu(bp::Gpu::dr, [&] {
                                    return sym_pp_draft_rows1_3step_dev_embed_argmax(
                                        q4_1, S[size_t(cur)].toks[1], sl_cur.next,
                                        hyb_d0, hyb_h0, hyb_dst_slot, mb_cur);
                                });
                                if (drw2_ok) fused_steps_ok = 3;
                            }
                            if (!drw2_ok && want_k >= 2) {
                                drw2_ok = prof.gpu(bp::Gpu::dr, [&] {
                                    return sym_pp_draft_rows1_2step_dev_embed_argmax(
                                        q4_1, S[size_t(cur)].toks[1], sl_cur.next,
                                        hyb_d0, hyb_h0, hyb_dst_slot, mb_cur);
                                });
                                if (drw2_ok) fused_steps_ok = 2;
                            }
                            if (!drw2_ok) {
                                drw2_ok = prof.gpu(bp::Gpu::dr, [&] {
                                    return sym_pp_draft_rows1_step0_fused_argmax(
                                        q4_1, S[size_t(cur)].toks[1], sl_cur.next,
                                        hyb_d0, hyb_h0, hyb_dst_slot, mb_cur, 0, /*need_own=*/false);
                                });
                                if (drw2_ok) fused_steps_ok = 1;
                            }
                        } else if (kept_cur == 3) {
                            if (want_k >= 2) {
                                drw2_ok = prof.gpu(bp::Gpu::dr, [&] {
                                    return sym_pp_draft_rows2_2step_dev_embed_argmax(
                                        q4_1, S[size_t(cur)].toks[1], S[size_t(cur)].toks[2], sl_cur.next,
                                        hyb_d0, hyb_h0, hyb_dst_slot, mb_cur);
                                });
                                if (drw2_ok) fused_steps_ok = 2;
                            }
                            if (!drw2_ok) {
                                drw2_ok = prof.gpu(bp::Gpu::dr, [&] {
                                    return sym_pp_draft_rows2_step0_fused_argmax(
                                        q4_1, S[size_t(cur)].toks[1], S[size_t(cur)].toks[2], sl_cur.next,
                                        hyb_d0, hyb_h0, hyb_dst_slot, mb_cur, 0, /*need_own=*/false);
                                });
                                if (drw2_ok) fused_steps_ok = 1;
                            }
                        } else {
                            drw2_ok = prof.gpu(bp::Gpu::dr, [&] {
                                return sym_pp_draft_rows3_2step_dev_embed_argmax(
                                    q4_1, S[size_t(cur)].toks[1], S[size_t(cur)].toks[2], S[size_t(cur)].toks[3], sl_cur.next,
                                    hyb_d0, hyb_h0, hyb_dst_slot, mb_cur);
                            });
                            if (drw2_ok) fused_steps_ok = 2;
                        }
                        if (drw2_ok) {
                            drw2_kept = kept_cur;
                            prof.record_draft(bp::Draft::drw2);
                            launch_drw2_truncate_async(cur, kept_cur, drw2_defer_st1, drw2_overlap_st1);
                            e1->on_keep(pos_old, kept_cur);
                            e1->on_after_keep(pos_old + kept_cur);
                            e1->pos_ = pos_old + kept_cur;
                            // Critical invariant: ONLY step0 commits exact hn_[kept_cur] at pos_old+kept_cur; NEVER step1/2!
                            if (kept_cur == 2) {
                                e1->ahead_pos_ = pos_old + 2;
                            } else {
                                e1->ahead_pos_ = e1->pos_;
                            }
                            e1->ahead_tok_ = sl_cur.next;
                            e1->stats_.tokens += kept_cur;
                            e1->win_ = 0;
                            bgen_check_cuda(cudaEventRecord(ev_dr, st1), "record hybrid DRW2/S2/S3 completion");
                            join_drw2_truncate(drw2_defer_st1, drw2_overlap_st1);
                        }
                    }

                    if (fused_steps_ok == 0) {
                        DeferredStateRestore defer_st1{};
                        keep_gpu1(cur, kept_cur, &defer_st1);
                        const bool overlap_st1 = (defer_st1.bytes > 0 && st1_copy && ev_pre_copy1 && ev_post_copy1);
                        if (overlap_st1) {
                            cudaSetDevice(1);
                            bgen_check_cuda(cudaEventRecord(ev_pre_copy1, st1), "record pre-copy1 (hybrid)");
                            bgen_check_cuda(cudaStreamWaitEvent(st1_copy, ev_pre_copy1, 0), "wait pre-copy1 (hybrid)");
                            bgen_check_cuda(cudaMemcpyAsync(defer_st1.dst, defer_st1.src, defer_st1.bytes,
                                                            cudaMemcpyDeviceToDevice, st1_copy),
                                            "async GPU1 state restore (hybrid)");
                            bgen_check_cuda(cudaEventRecord(ev_post_copy1, st1_copy), "record post-copy1 (hybrid)");
                        }
                        if (want_k >= 1 && q4_1) {
                            cudaSetDevice(1);
                            e1->hold(S[size_t(cur)].seq);
                            if (want_k == 3) {
                                const bool ok3 = prof.gpu(bp::Gpu::dr, [&] {
                                    return sym_pp_draft_3step_dev_embed_argmax(
                                        q4_1, sl_cur.next, hyb_d0, hyb_h0, hyb_dst_slot, mb_cur);
                                });
                                if (ok3) fused_steps_ok = 3;
                            }
                            if (fused_steps_ok == 0 && want_k >= 2) {
                                const bool ok2 = prof.gpu(bp::Gpu::dr, [&] {
                                    return sym_pp_draft_2step_dev_embed_argmax(
                                        q4_1, sl_cur.next, hyb_d0, hyb_h0, hyb_dst_slot, mb_cur);
                                });
                                if (ok2) fused_steps_ok = 2;
                            }
                            if (fused_steps_ok == 0) {
                                const bool ok1 = prof.gpu(bp::Gpu::dr, [&] {
                                    return sym_pp_draft_step_fused_argmax(
                                        q4_1, sl_cur.next, /*i=*/0, hyb_d0, hyb_h0, hyb_dst_slot, mb_cur,
                                        /*split_blocks=*/0, /*need_own=*/false);
                                });
                                if (ok1) fused_steps_ok = 1;
                            }
                            if (fused_steps_ok > 0) {
                                // Wave X56: Multi-step fused hybrid graphs (k=1..3) are not un-fused fallback.
                                prof.record_draft(bp::Draft::drbt);
                                // Critical invariant: ONLY step0 commits exact hn_[0] at pos_after; NEVER set pos_after+1/2!
                                e1->ahead_pos_ = e1->pos_;
                                e1->ahead_tok_ = sl_cur.next;
                                bgen_check_cuda(cudaEventRecord(ev_dr, st1), "record hybrid DRFT1/2/3 completion");
                            }
                        }
                        if (defer_st1.bytes > 0) {
                            cudaSetDevice(1);
                            if (overlap_st1) {
                                bgen_check_cuda(cudaStreamWaitEvent(st1, ev_post_copy1, 0),
                                                "join async GPU1 state restore (hybrid)");
                            } else {
                                bgen_check_cuda(cudaMemcpyAsync(defer_st1.dst, defer_st1.src, defer_st1.bytes,
                                                                cudaMemcpyDeviceToDevice, st1),
                                                "commit deferred GPU1 state (hybrid)");
                            }
                        }
                    }

                    // Immediately enqueue stage1(nxt) behind ev_dr on GPU1 (zero GPU1 bubble!).
                    cudaSetDevice(1);
                    e1->hold(S[size_t(nxt)].seq);
                    st1_nxt_ok = stage1_with_profile(nxt, mb_nxt, [&] {
                        return sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen,
                                                    /*picks=*/true, mb_nxt, 0, pp1_snap(nxt),
                                                    pp1_key(nxt));
                    });
                    if (!keep0_done) {
                        keep_gpu0(cur, kept_cur);
                        keep0_done = true;
                    }
                    flush_emitted_tokens(pending_emit);
                    if (fused_steps_ok > 0) {
                        row0_preloaded = sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur);
                        cudaSetDevice(1);
                        wait_native_draft();
                        g_next = hyb_h0[0].token;
                        if (fused_steps_ok >= 2) g_next2 = hyb_h0[1].token;
                        if (fused_steps_ok >= 3) g_next3 = hyb_h0[2].token;
                    }
                } else if (!want_wlen3_cur) {
                    bool has_dr = false;
                    const bool try_drw2 = want_next_cur && kept_cur == 2 &&
                                          (S[size_t(cur)].wlen == 2 || (!S[size_t(cur)].parity1 && S[size_t(cur)].wlen > 2)) &&
                                          q4_1 && e1->draft_ && (e1->ahead_pos_ == pos_old) &&
                                          (S[size_t(cur)].toks[0] == e1->ahead_tok_) &&
                                          can_guess_next(sl_cur, pos_old + 2);
                    const bool try_drw2_m2 = want_next_cur && kept_cur == 3 &&
                                             (S[size_t(cur)].wlen == 3 || (!S[size_t(cur)].parity1 && S[size_t(cur)].wlen > 3)) &&
                                             q4_1 && e1->draft_ && (e1->ahead_pos_ == pos_old) &&
                                             (S[size_t(cur)].toks[0] == e1->ahead_tok_) &&
                                             can_guess_next(sl_cur, pos_old + 3);
                    if (try_drw2) {
                        DeferredStateRestore drw2_defer_st1{};
                        bool drw2_overlap_st1 = false;
                        prepare_drw2_truncate(cur, 2, drw2_defer_st1, drw2_overlap_st1);
                        int32_t drw2_tok1 = S[size_t(cur)].toks[1];
                        if (S[size_t(cur)].is_sibling_tree && S[size_t(cur)].last_hit_branch >= 2) {
                            const int hb = S[size_t(cur)].last_hit_branch;
                            const size_t dh = size_t(q4_1->hc_dim_);
                            cudaSetDevice(1);
                            gm::musa_launch_copy_f32_vec4_bar_safe(
                                e1->hn_ + 2u * dh,
                                e1->hn_ + size_t(1 + hb) * dh,
                                int(dh), st1);
                            drw2_tok1 = S[size_t(cur)].toks[hb];
                        }
                        drw2_ok = prof.gpu(bp::Gpu::dr, [&] {
                            return sym_pp_draft_rows1_step0_fused_argmax(
                                q4_1, drw2_tok1, sl_cur.next,
                                e1->d_picks_ + dr0_dst, e1->h_picks_ + dr0_dst, dr0_dst, mb_cur,
                                wait_guard.armed ? b2_split_b : 0, /*need_own=*/false);
                        });
                        if (drw2_ok) {
                            drw2_kept = 2;
                            prof.record_draft(bp::Draft::drw2);
                            wait_guard.armed = false;
                            launch_drw2_truncate_async(cur, 2, drw2_defer_st1, drw2_overlap_st1);
                            e1->on_keep(pos_old, 2);
                            e1->on_after_keep(pos_old + 2);
                            e1->pos_ = pos_old + 2;
                            e1->ahead_pos_ = pos_old + 2;
                            e1->ahead_tok_ = sl_cur.next;
                            e1->stats_.tokens += 2;
                            e1->win_ = 0;
                            bgen_check_cuda(cudaEventRecord(ev_dr, st1), "record DRW2 draft completion");
                            join_drw2_truncate(drw2_defer_st1, drw2_overlap_st1);
                            has_dr = true;
                        }
                    } else if (try_drw2_m2) {
                        DeferredStateRestore drw2_defer_st1{};
                        bool drw2_overlap_st1 = false;
                        prepare_drw2_truncate(cur, 3, drw2_defer_st1, drw2_overlap_st1);
                        drw2_ok = prof.gpu(bp::Gpu::dr, [&] {
                            return sym_pp_draft_rows2_step0_fused_argmax(
                                q4_1, S[size_t(cur)].toks[1], S[size_t(cur)].toks[2], sl_cur.next,
                                e1->d_picks_ + dr0_dst, e1->h_picks_ + dr0_dst, dr0_dst, mb_cur,
                                wait_guard.armed ? b2_split_b : 0, /*need_own=*/false);
                        });
                        if (drw2_ok) {
                            drw2_kept = 3;
                            prof.record_draft(bp::Draft::drw2);
                            wait_guard.armed = false;
                            launch_drw2_truncate_async(cur, 3, drw2_defer_st1, drw2_overlap_st1);
                            e1->on_keep(pos_old, 3);
                            e1->on_after_keep(pos_old + 3);
                            e1->pos_ = pos_old + 3;
                            e1->ahead_pos_ = e1->pos_;
                            e1->ahead_tok_ = sl_cur.next;
                            e1->stats_.tokens += 3;
                            e1->win_ = 0;
                            bgen_check_cuda(cudaEventRecord(ev_dr, st1), "record DRW2_M2_S1 draft completion");
                            join_drw2_truncate(drw2_defer_st1, drw2_overlap_st1);
                            has_dr = true;
                        }
                    }
                    if (!drw2_ok) {
                        DeferredStateRestore defer_st1{};
                        keep_gpu1(cur, kept_cur, &defer_st1);
                        const bool overlap_st1 = (defer_st1.bytes > 0 && st1_copy && ev_pre_copy1 && ev_post_copy1);
                        if (overlap_st1) {
                            // O-16 CDM Copy Engine || Compute heterogeneous overlap:
                            // Enqueue 13-layer GDN state_ D2D restore onto st1_copy in parallel with blk.40 draft!
                            cudaSetDevice(1);
                            bgen_check_cuda(cudaEventRecord(ev_pre_copy1, st1), "record pre-copy1");
                            bgen_check_cuda(cudaStreamWaitEvent(st1_copy, ev_pre_copy1, 0), "wait pre-copy1");
                            bgen_check_cuda(cudaMemcpyAsync(defer_st1.dst, defer_st1.src, defer_st1.bytes,
                                                            cudaMemcpyDeviceToDevice, st1_copy), "async GPU1 state restore");
                            bgen_check_cuda(cudaEventRecord(ev_post_copy1, st1_copy), "record post-copy1");
                        }
                        // Write draft(cur) into disjoint pick slot dr0_dst (stage1(nxt) writes [0..1] or [0..2])!
                        has_dr = want_next_cur
                                     ? launch_draft_slot(cur, dr0_dst, mb_cur, ev_dr,
                                                         wait_guard.armed ? b2_split_b : 0,
                                                         &wait_guard.armed)
                                     : false;
                        // Unconditionally join deferred 13-layer GDN state_ restore on st1 AFTER ev_dr
                        // (before stage1(nxt) and even if want_next_cur == false -> 0 race, 0 lost rollback!).
                        if (defer_st1.bytes > 0) {
                            cudaSetDevice(1);
                            if (overlap_st1) {
                                bgen_check_cuda(cudaStreamWaitEvent(st1, ev_post_copy1, 0), "join async GPU1 state restore");
                            } else {
                                bgen_check_cuda(cudaMemcpyAsync(defer_st1.dst, defer_st1.src, defer_st1.bytes,
                                                                cudaMemcpyDeviceToDevice, st1), "commit deferred GPU1 state");
                            }
                        }
                    }
                    if (wait_guard.armed) {
#if defined(__MUSA_BUILD__)
                        gm::sym_lmhead_abort_gpu0_wait(st1);
#endif
                        wait_guard.armed = false;
                    }

                    // Immediately enqueue stage1(nxt) onto GPU1 behind ev_dr (0 wait for GPU1!)
                    cudaSetDevice(1);
                    e1->hold(S[size_t(nxt)].seq);
                    st1_nxt_ok = stage1_with_profile(nxt, mb_nxt, [&] {
                        return sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen,
                                                    /*picks=*/true, mb_nxt, 0, pp1_snap(nxt),
                                                    pp1_key(nxt), /*split_lmhead=*/false,
                                                    /*push_hn_slot=*/-1, /*prev_hn_slot=*/-1,
                                                    /*sibling_tree=*/S[size_t(nxt)].is_sibling_tree);
                    });

                    // Default path (b2_split_b == 0): enqueue keep_gpu0(cur) now while GPU1 runs DRW2+stage1(nxt),
                    // strictly BEFORE ev_dr sync and next stage0(cur)!
                    if (!keep0_done) {
                        keep_gpu0(cur, kept_cur);
                        keep0_done = true;
                    }

                    // Wave M5-A1: Flush stdout BT/BDONE lines AFTER GPU1 keep1+draft+stage1(nxt) are in-flight!
                    flush_emitted_tokens(pending_emit);

                    // Wave M6-B: Preload cur's row-0 CPU embedding into pinned h_r0[mb_cur] + h_at[0][mb_cur][0..1]
                    // while waiting for ev_dr (pure CPU, NO H2D, NO e0.cover, 0 race with st0/dma_st[0]!).
                    if (want_next_cur && has_dr) {
                        row0_preloaded = sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur);
                    }

                    // Only wait on ev_dr (~0.6-0.8 ms keep1 + split draft), NEVER on stage1(nxt) (~10 ms)!
                    S[size_t(cur)].diag_has_top4 = false;
                    if (has_dr) {
                        cudaSetDevice(1);
                        wait_native_draft();
                        g_next = e1->h_picks_[dr0_dst].token;
#if defined(__MUSA_BUILD__)
                        if ((b2_top2_tree_ready || musa_mtp_topk_diag_enabled()) && g_next >= 0) {
                            int32_t* h_top4 = nullptr;
                            if (musa_mtp_topk_diag_buffers(1, nullptr, &h_top4) && h_top4) {
                                for (int k = 0; k < 4; ++k) S[size_t(cur)].diag_top4[k] = h_top4[k];
                                S[size_t(cur)].diag_has_top4 = true;
                            }
                        }
#endif
                    }
                } else {
                    if (wait_guard.armed) {
#if defined(__MUSA_BUILD__)
                        gm::sym_lmhead_abort_gpu0_wait(st1);
#endif
                        wait_guard.armed = false;
                    }
                    // Wave X3-C + Wave X41-D: Zero-host-sync 2-step single Graph (DRW2S2 / DRW2_M2 / DRFT2).
                    // Enqueues stage1(nxt) BEFORE ev_dr sync (0 GPU1 bubble, 1x 16 B D2H, 1x wait_native_draft)!
                    bool fused_2step_ok = false;
                    const bool try_drw2s2 =
                        (dr0_dst + 1 == kDr1Dst) &&
                        ((kept_cur == 2 && (S[size_t(cur)].wlen == 2 || (!S[size_t(cur)].parity1 && S[size_t(cur)].wlen > 2))) ||
                         (kept_cur == 3 && (S[size_t(cur)].wlen == 3 || (!S[size_t(cur)].parity1 && S[size_t(cur)].wlen > 3))) ||
                         (kept_cur == 4 && (S[size_t(cur)].wlen == 4 || (!S[size_t(cur)].parity1 && S[size_t(cur)].wlen > 4)))) &&
                        q4_1 && e1->draft_ && (e1->ahead_pos_ == pos_old) &&
                        (S[size_t(cur)].toks[0] == e1->ahead_tok_);
                    if (try_drw2s2) {
                        cudaSetDevice(1);
                        e1->hold(S[size_t(cur)].seq);
                        DeferredStateRestore drw2_defer_st1{};
                        bool drw2_overlap_st1 = false;
                        prepare_drw2_truncate(cur, kept_cur, drw2_defer_st1, drw2_overlap_st1);
                        if (kept_cur == 2) {
                            drw2_ok = prof.gpu(bp::Gpu::dr, [&] {
                                return sym_pp_draft_rows1_2step_dev_embed_argmax(
                                    q4_1, S[size_t(cur)].toks[1], sl_cur.next,
                                    e1->d_picks_ + dr0_dst, e1->h_picks_ + dr0_dst, dr0_dst, mb_cur);
                            });
                        } else if (kept_cur == 3) {
                            drw2_ok = prof.gpu(bp::Gpu::dr, [&] {
                                return sym_pp_draft_rows2_2step_dev_embed_argmax(
                                    q4_1, S[size_t(cur)].toks[1], S[size_t(cur)].toks[2], sl_cur.next,
                                    e1->d_picks_ + dr0_dst, e1->h_picks_ + dr0_dst, dr0_dst, mb_cur);
                            });
                        } else {
                            drw2_ok = prof.gpu(bp::Gpu::dr, [&] {
                                return sym_pp_draft_rows3_2step_dev_embed_argmax(
                                    q4_1, S[size_t(cur)].toks[1], S[size_t(cur)].toks[2], S[size_t(cur)].toks[3], sl_cur.next,
                                    e1->d_picks_ + dr0_dst, e1->h_picks_ + dr0_dst, dr0_dst, mb_cur);
                            });
                        }
                        if (drw2_ok) {
                            drw2_kept = kept_cur;
                            prof.record_draft(bp::Draft::drw2);
                            launch_drw2_truncate_async(cur, kept_cur, drw2_defer_st1, drw2_overlap_st1);
                            e1->on_keep(pos_old, kept_cur);
                            e1->on_after_keep(pos_old + kept_cur);
                            e1->pos_ = pos_old + kept_cur;
                            // Critical invariant: ONLY step0 commits exact hn_[kept_cur] at pos_old+kept_cur; NEVER step1!
                            if (kept_cur == 2) {
                                e1->ahead_pos_ = pos_old + 2;
                            } else {
                                e1->ahead_pos_ = e1->pos_;
                            }
                            e1->ahead_tok_ = sl_cur.next;
                            e1->stats_.tokens += kept_cur;
                            e1->win_ = 0;
                            bgen_check_cuda(cudaEventRecord(ev_dr, st1), "record DRW2S2 draft completion");
                            join_drw2_truncate(drw2_defer_st1, drw2_overlap_st1);
                            fused_2step_ok = true;
                        }
                    }

                    if (!fused_2step_ok) {
                        DeferredStateRestore defer_st1{};
                        keep_gpu1(cur, kept_cur, &defer_st1);
                        const bool overlap_st1 = (defer_st1.bytes > 0 && st1_copy && ev_pre_copy1 && ev_post_copy1);
                        if (overlap_st1) {
                            cudaSetDevice(1);
                            bgen_check_cuda(cudaEventRecord(ev_pre_copy1, st1), "record pre-copy1 (DRFT2)");
                            bgen_check_cuda(cudaStreamWaitEvent(st1_copy, ev_pre_copy1, 0), "wait pre-copy1 (DRFT2)");
                            bgen_check_cuda(cudaMemcpyAsync(defer_st1.dst, defer_st1.src, defer_st1.bytes,
                                                            cudaMemcpyDeviceToDevice, st1_copy),
                                            "async GPU1 state restore (DRFT2)");
                            bgen_check_cuda(cudaEventRecord(ev_post_copy1, st1_copy), "record post-copy1 (DRFT2)");
                        }
                        if (dr0_dst + 1 == kDr1Dst && q4_1) {
                            cudaSetDevice(1);
                            e1->hold(S[size_t(cur)].seq);
                            fused_2step_ok = prof.gpu(bp::Gpu::dr, [&] {
                                return sym_pp_draft_2step_dev_embed_argmax(
                                    q4_1, sl_cur.next, e1->d_picks_ + dr0_dst, e1->h_picks_ + dr0_dst,
                                    dr0_dst, mb_cur);
                            });
                            if (fused_2step_ok) {
                                prof.record_draft(bp::Draft::drft2);
                                // Critical invariant: ONLY step0 commits exact hn_[0] at pos_after; NEVER set pos_after+1!
                                e1->ahead_pos_ = e1->pos_;
                                e1->ahead_tok_ = sl_cur.next;
                                bgen_check_cuda(cudaEventRecord(ev_dr, st1), "record DRFT2 draft completion");
                            }
                        }
                        if (defer_st1.bytes > 0) {
                            cudaSetDevice(1);
                            if (overlap_st1) {
                                bgen_check_cuda(cudaStreamWaitEvent(st1, ev_post_copy1, 0),
                                                "join async GPU1 state restore (DRFT2)");
                            } else {
                                bgen_check_cuda(cudaMemcpyAsync(defer_st1.dst, defer_st1.src, defer_st1.bytes,
                                                                cudaMemcpyDeviceToDevice, st1),
                                                "commit deferred GPU1 state (DRFT2)");
                            }
                        }
                    }

                    if (fused_2step_ok) {
                        // Immediately enqueue stage1(nxt) behind ev_dr on GPU1 (zero GPU1 bubble!).
                        cudaSetDevice(1);
                        e1->hold(S[size_t(nxt)].seq);
                        st1_nxt_ok = stage1_with_profile(nxt, mb_nxt, [&] {
                            return sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen,
                                                        /*picks=*/true, mb_nxt, 0, pp1_snap(nxt),
                                                        pp1_key(nxt));
                        });
                        if (!keep0_done) {
                            keep_gpu0(cur, kept_cur);
                            keep0_done = true;
                        }
                        flush_emitted_tokens(pending_emit);
                        row0_preloaded = sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur);
                        cudaSetDevice(1);
                        wait_native_draft();
                        g_next = e1->h_picks_[dr0_dst].token;
                        g_next2 = e1->h_picks_[kDr1Dst].token;
                        if (b2_mtp_conf_min_prob > 0.0f && g_next >= 0 && g_next2 >= 0) {
                            const float p0 = e1->h_picks_[dr0_dst].prob;
                            const float p1 = e1->h_picks_[kDr1Dst].prob;
                            if (p0 < b2_mtp_conf_min_prob || p1 < b2_mtp_conf_min_prob) {
                                g_next2 = -1;
                            }
                        }
                    } else {
                        // Fail-closed fallback: original 2-sync host-staged 2-step path.
                        const bool has_dr0 = launch_draft_slot_step(
                            cur, sl_cur.next, /*step_i=*/0, dr0_dst, mb_cur, ev_dr,
                            /*split_blocks=*/0, /*gpu0_armed=*/nullptr, /*need_own=*/true);
                        if (!keep0_done) {
                            keep_gpu0(cur, kept_cur);
                            keep0_done = true;
                        }
                        flush_emitted_tokens(pending_emit);
                        float dr0_prob = 1.0f;
                        if (has_dr0) {
                            row0_preloaded = sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur);
                            cudaSetDevice(1);
                            wait_native_draft();
                            g_next = e1->h_picks_[dr0_dst].token;
                            dr0_prob = e1->h_picks_[dr0_dst].prob;
                        }
                        const bool conf_ok_dr0 = (b2_mtp_conf_min_prob <= 0.0f) || (dr0_prob >= b2_mtp_conf_min_prob);
                        const bool has_dr1 = (g_next >= 0) && conf_ok_dr0 && launch_draft_slot_step(
                            cur, g_next, /*step_i=*/1, kDr1Dst, mb_cur, ev_dr,
                            /*split_blocks=*/0, /*gpu0_armed=*/nullptr, /*need_own=*/false);
                        cudaSetDevice(1);
                        e1->hold(S[size_t(nxt)].seq);
                        st1_nxt_ok = stage1_with_profile(nxt, mb_nxt, [&] {
                            return sym_pp_window_stage1(e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen,
                                                        /*picks=*/true, mb_nxt, 0, pp1_snap(nxt),
                                                        pp1_key(nxt));
                        });
                        if (has_dr1) {
                            cudaSetDevice(1);
                            wait_native_draft();
                            g_next2 = e1->h_picks_[kDr1Dst].token;
                            if (b2_mtp_conf_min_prob > 0.0f && g_next2 >= 0 &&
                                e1->h_picks_[kDr1Dst].prob < b2_mtp_conf_min_prob) {
                                g_next2 = -1;
                            }
                        }
                    }
                }

                ++rounds_done;

                if (!st1_nxt_ok) {
                    if (drw2_ok && drw2_kept > 0 && q4_1) {
                        // Restore external hn_[0] invariant before synchronizing/throwing after DRW2.
                        cudaSetDevice(1);
                        e1->hold(S[size_t(cur)].seq);
                        if (drw2_kept == 2) {
                            copy2(e1->hn_ + 2u * size_t(q4_1->hc_dim_), e1->hn_, q4_1->hc_dim_,
                                  nullptr, nullptr, 0, st1);
                        } else {
                            copy2(e1->hn_ + size_t(drw2_kept) * size_t(q4_1->hc_dim_), e1->hn_, q4_1->hc_dim_,
                                  nullptr, nullptr, 0, st1);
                        }
                    }
                    cudaSetDevice(1); (void)cudaStreamSynchronize(st1);
                    cudaSetDevice(0); (void)cudaStreamSynchronize(st0);
                    throw std::runtime_error("musa_sym_pp_bgen_mtp_tiktok: GPU1 stage1 failed");
                }
                if (!want_next_cur) break;

                for (int wi = 0; wi < 8; ++wi) S[size_t(cur)].toks[wi] = 0;
                S[size_t(cur)].toks[0] = sl_cur.next;
                S[size_t(cur)].toks[1] = (g_next >= 0) ? g_next : 0;
                S[size_t(cur)].toks[2] = (g_next >= 0 && g_next2 >= 0) ? g_next2 : 0;
                S[size_t(cur)].toks[3] = (g_next >= 0 && g_next2 >= 0 && g_next3 >= 0) ? g_next3 : 0;
                S[size_t(cur)].is_sibling_tree = false;
                S[size_t(cur)].last_hit_branch = 0;
                int next_wlen = 1;
                if (g_next >= 0) {
                    next_wlen = 2;
                    if (g_next2 >= 0) {
                        next_wlen = 3;
                        if (g_next3 >= 0) next_wlen = 4;
                    } else if (b2_top2_tree_ready && S[size_t(cur)].diag_has_top4 &&
                               S[size_t(cur)].diag_top4[0] == g_next) {
                        const int req_wlen = (b2_top2_tree_mode >= 2) ? 4 : 3;
                        int w = 2;
                        for (int k = 1; k < 4 && w < req_wlen; ++k) {
                            const int32_t cand = S[size_t(cur)].diag_top4[k];
                            if (cand < 0 || cand >= e0.n_vocab_) continue;
                            bool dup = false;
                            for (int j = 1; j < w; ++j) {
                                if (S[size_t(cur)].toks[j] == cand) { dup = true; break; }
                            }
                            if (!dup) S[size_t(cur)].toks[w++] = cand;
                        }
                        if (w >= 3) {
                            next_wlen = w;
                            S[size_t(cur)].is_sibling_tree = true;
                        }
                    }
                }
                S[size_t(cur)].mtp_wlen = next_wlen;
                if (!S[size_t(cur)].is_sibling_tree && b2_hybrid_suffix_on && next_wlen >= 2 && next_wlen < b2_hybrid_max_wlen) {
                    next_wlen += extend_with_suffix_hybrid(cur, pos_after, next_wlen, b2_hybrid_max_wlen);
                } else if (!S[size_t(cur)].is_sibling_tree && b2_suffix_mtp_ready && g_next >= 0 && g_next2 < 0) {
                    next_wlen += extend_with_suffix(cur, pos_after, g_next);
                }
                S[size_t(cur)].wlen = next_wlen;
                const bool r34_skip_reconcile =
                    musa_gdn_r34_snaps_enabled() && !S[size_t(cur)].is_sibling_tree &&
                    (S[size_t(cur)].wlen == 3 || S[size_t(cur)].wlen == 4);
                if (use_pingpong && !r34_skip_reconcile && S[size_t(cur)].wlen > 2 &&
                    (S[size_t(cur)].parity0 || S[size_t(cur)].parity1)) {
                    reconcile_pingpong_to_bank0(cur);
                }

                cudaSetDevice(0);
                e0.hold(S[size_t(cur)].seq);
                {
                    auto pp0 = arm_pp0(cur);
                    bool st0_cur_ok = stage0_with_profile([&] {
                        return sym_pp_window_stage0(&e0, S[size_t(cur)].toks, S[size_t(cur)].wlen, nullptr,
                                                    mb_cur, mb_nxt, pp0_snap(cur), pp0_key(cur),
                                                    row0_preloaded, /*sibling_tree=*/S[size_t(cur)].is_sibling_tree);
                    });
                    if (!st0_cur_ok && S[size_t(cur)].is_sibling_tree) {
                        // Fail-closed: fall back to linear wlen=2 without aborting.
                        S[size_t(cur)].is_sibling_tree = false;
                        S[size_t(cur)].wlen = 2;
                        S[size_t(cur)].mtp_wlen = 2;
                        st0_cur_ok = stage0_with_profile([&] {
                            return sym_pp_window_stage0(&e0, S[size_t(cur)].toks, S[size_t(cur)].wlen, nullptr,
                                                        mb_cur, mb_nxt, pp0_snap(cur), pp0_key(cur),
                                                        row0_preloaded, /*sibling_tree=*/false);
                        });
                    }
                    if (!st0_cur_ok) {
                        pp0.disarm();
                        if (drw2_ok && drw2_kept > 0 && q4_1) {
                            // Restore external hn_[0] invariant if exiting early after DRW2 skipped copy2(hn_+kept*dh -> hn_).
                            cudaSetDevice(1);
                            e1->hold(S[size_t(cur)].seq);
                            if (drw2_kept == 2) {
                                copy2(e1->hn_ + 2u * size_t(q4_1->hc_dim_), e1->hn_, q4_1->hc_dim_,
                                      nullptr, nullptr, 0, st1);
                            } else {
                                copy2(e1->hn_ + size_t(drw2_kept) * size_t(q4_1->hc_dim_), e1->hn_, q4_1->hc_dim_,
                                      nullptr, nullptr, 0, st1);
                            }
                        }
                        break; // Drain in-flight nxt cleanly below!
                    }
                }
                cur = nxt;
                nxt = nxt2;
                std::swap(mb_cur, mb_nxt);

// === HERD_MUSA_B2_GPU0_DRAFT (final drain) (STRIP_LOSER_OFF, features/grouped-moe/src/seams.cpp:25542) ===
        if (use_gpu0_draft) {
            keep_gpu1_main_only(nxt, kept_nxt);
            cudaSetDevice(0);
            bgen_check_cuda(cudaStreamWaitEvent(st0, ev_dr0, 0), "serialize final GPU0 keep0 after e_dr0");
            keep_gpu0(nxt, kept_nxt);
            cudaSetDevice(0);
            bgen_check_cuda(cudaEventRecord(ev_st0_done, st0), "record final GPU0 keep0 done");
            // Strictly consume the final in-flight GPU1->GPU0 hn DMA on mb_nxt so tx/rx seq stay conserved!
            gm::sym_pp_wait_hn_dma_done(mb_nxt);
            cudaSetDevice(0);
            q4_dr0->hold(S[size_t(nxt)].seq);
            bgen_check_cuda(cudaStreamWaitEvent(st_dr0, ev_st0_done, 0), "serialize final GPU0 dr0");
            const size_t dh = size_t(q4_dr0->hc_dim_);
            if (!gm::sym_pp_recv_hn_on_gpu0_async(mb_nxt, q4_dr0->hn_ + dh,
                                                  size_t(S[size_t(nxt)].wlen) * dh * sizeof(float), st_dr0)) {
                throw std::runtime_error("musa_sym_pp_bgen_mtp_tiktok: final recv_hn_on_gpu0 failed");
            }
            if (S[size_t(nxt)].is_sibling_tree && kept_nxt == 2 && S[size_t(nxt)].last_hit_branch >= 2) {
                const int hb = S[size_t(nxt)].last_hit_branch;
                gm::musa_launch_copy_f32_vec4_bar_safe(
                    q4_dr0->hn_ + 2u * dh,
                    q4_dr0->hn_ + size_t(1 + hb) * dh,
                    int(dh), st_dr0);
                S[size_t(nxt)].toks[1] = S[size_t(nxt)].toks[hb];
            }
            keep_dr0(nxt, kept_nxt);
            // Restore external hn_[0] invariant for any slot whose last beat ran DRW2 (skipped copy2).
            for (int idx = 0; idx < N; ++idx) {
                if (dr0_drw2_dirty[idx]) {
                    q4_dr0->hold(S[size_t(idx)].seq);
                    copy2(q4_dr0->hn_ + 2u * dh, q4_dr0->hn_, int(dh), nullptr, nullptr, 0, st_dr0);
                    dr0_drw2_dirty[idx] = false;
                }
            }
            bgen_check_cuda(cudaStreamSynchronize(st_dr0), "finish final GPU0 e_dr0 drain");
            // Sync blk.40 KV delta [dr0_pos_enter[idx], pos_after) + hn_[0] + ahead_pos/tok back to e1.
            for (int idx = 0; idx < N; ++idx) {
                cudaSetDevice(0);
                q4_dr0->hold(S[size_t(idx)].seq);
                const int64_t p_end = q4_dr0->pos_;
                if (!sync_blk40_kv_and_hn(q4_dr0, q4_1, S[size_t(idx)].seq, dr0_pos_enter[idx], p_end)) {
                    throw std::runtime_error("musa_sym_pp_bgen_mtp_tiktok: final sync_blk40_kv_and_hn to e1 failed");
                }
            }
        } else {
            keep_gpu1(nxt, kept_nxt);
            keep_gpu0(nxt, kept_nxt);
        }

// === HERD_ROCM_SYM_TP2_AR_FP16 (MAKE_UNCONDITIONAL_ON, features/grouped-moe/src/musa_sym_tp2.hpp:64-75) ===
// Unused inline header parser removed after folding HERD_ROCM_SYM_TP2_AR_FP16 to unconditional ON in musa_sym_tp2.hip.
// Strict fail-closed parser for HERD_ROCM_SYM_TP2_AR_FP16 (host-testable without HIP build).
// Accepts nullptr / "" / "0" -> false (exact FP32 mailbox), "1" -> true (2x compressed FP16 mailbox);
// any other value aborts immediately.
inline bool sym_tp2_parse_rocm_ar_fp16_env_value(const char* v) noexcept {
    if (!v || v[0] == '\0') return false;
    if (v[0] == '0' && v[1] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    std::fprintf(stderr,
                 "[herd-sym-tp2] FATAL: invalid HERD_ROCM_SYM_TP2_AR_FP16='%s' (expected '0' or '1')\n",
                 v);
    std::abort();
}
