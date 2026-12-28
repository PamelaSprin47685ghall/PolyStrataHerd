// herd/patch.cpp — seam runtime, module discovery, and the one installer.
//
// Compiled twice: once into herd_core (libraries only), once into herd-probe with
// HERD_PROBE_MAIN (adds the smoke test). The probe therefore exercises the
// runtime that ships.
#include <herd/env.hpp>
#include <herd/patch.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <dobby.h>

extern "C" {
// The linker synthesises these for sections called `herd_seams` and
// `herd_modules`. Every entry is constant-initialized, so both ranges are
// readable before any dynamic initialization runs.
extern const herd::SeamDesc __start_herd_seams[];
extern const herd::SeamDesc __stop_herd_seams[];
extern const herd::ModuleDesc __start_herd_modules[];
extern const herd::ModuleDesc __stop_herd_modules[];

// Forces each section to exist even when this translation unit declares no
// entry: GNU ld only defines the __start_/__stop_ pair for sections that are
// present. Walkers skip a null name, which is exactly what both anchors are.
// Array-of-one + aligned(8): a scalar object picks up 64-byte section alignment
// while the walker steps sizeof(the descriptor). Do not simplify back to a scalar.
__attribute__((used HERD_ATTR_RETAIN, aligned(8), section(HERD_SEAM_SECTION)))
const herd::SeamDesc herd_seam_section_anchor[1] = {
    {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr}};

__attribute__((used HERD_ATTR_RETAIN, aligned(8), section(HERD_MODULE_SECTION)))
const herd::ModuleDesc herd_module_section_anchor[1] = {
    {nullptr, nullptr, nullptr, false, nullptr, nullptr, nullptr}};
}

// Declared before either walker. install_with_spec lives in namespace herd, so
// a helper inside the file-scope anonymous namespace is the wrong home.
template <typename Desc>
static void require_section_stride(const char * section, const Desc * start, const Desc * stop) {
    const auto start_addr = reinterpret_cast<std::uintptr_t>(start);
    const auto stop_addr = reinterpret_cast<std::uintptr_t>(stop);
    if (stop_addr < start_addr || (stop_addr - start_addr) % sizeof(Desc) != 0) {
        std::fprintf(stderr,
                     "[herd] FATAL section '%s': span %llu bytes is not a multiple of "
                     "sizeof=%zu; a walker stepping by sizeof would read padding as fields\n",
                     section,
                     static_cast<unsigned long long>(stop_addr < start_addr ? 0 : stop_addr - start_addr),
                     sizeof(Desc));
        std::fflush(stderr);
        std::abort();
    }
}

namespace {

constexpr int kMaxSeams   = 256;
constexpr int kMaxModules = 32;

// The priority-102 installer writes these entries before ordinary initializers.
constinit herd::Seam g_seams[kMaxSeams]{};
// Published, not merely shared: see add_for(). The table is filled from a
// constructor, but find() is called from working threads and from static
// destructors, so the counter is the hand-off between those lifetimes.
std::atomic<int>  g_seam_count{0};
std::atomic<bool> g_registration_closed{false};

// Installation is a three-state machine, and the state is the only thing that
// decides who installs.
//
//   idle -> installing -> live
//
// The winner is the thread that moves idle to installing. A thread that arrives
// while installing waits for live and then reads the published count: a caller
// never sees a half-installed table, and never a zero that means "not yet".
enum install_state : int { kInstallIdle = 0, kInstallInstalling = 1, kInstallLive = 2 };
std::atomic<int> g_install_state{0};
// Published by the installer with release, read by everyone else with acquire.
std::atomic<int> g_installed_count{0};
// True only in the thread that is installing. A replacement that called
// install_all() would otherwise wait on the state its own frame set.
thread_local bool t_installing = false;
// Set while a selected module's register_seams() runs, so add() tags the seam
// with that module without every call site repeating the name.
thread_local const char * t_registering_module = nullptr;

// A spin lock, not std::mutex. Registration closes from constructor(102). A
// namespace-scope std::mutex is not constant-initialized by the standard, so
// using one there is static-initialization-order roulette. The flag is a plain
// atomic<bool> (constexpr constructor, constant argument) and the lock class has
// no data members, so neither object has a dynamic initialization to lose.
std::atomic<bool> g_registry_held{false};

class registry_lock {
public:
    void lock() noexcept {
        bool expected = false;
        while (!g_registry_held.compare_exchange_weak(expected, true,
                                                      std::memory_order_acquire,
                                                      std::memory_order_relaxed)) {
            expected = false;
        }
    }
    void unlock() noexcept { g_registry_held.store(false, std::memory_order_release); }
};

registry_lock g_registry_lock;

struct registry_guard {
    registry_guard() noexcept  { g_registry_lock.lock(); }
    ~registry_guard() noexcept { g_registry_lock.unlock(); }
    registry_guard(const registry_guard &) = delete;
    registry_guard & operator=(const registry_guard &) = delete;
};

constexpr const char * kLog = "[herd]";

struct RuntimeModule {
    const herd::ModuleDesc * desc = nullptr;
    herd::ModuleStatus       status = herd::ModuleStatus::Available;
    int                      seams_registered = 0;
    int                      seams_installed  = 0;
    bool                     selected = false;
};

// Protected by g_registry_lock. Callers must NOT hold g_registry_lock across
// module callbacks (preflight / register_seams / on_loaded) or DobbyHook,
// because register_seams invokes herd::add_for() which acquires it.
constinit RuntimeModule g_modules[kMaxModules]{};
int           g_module_count = 0;
bool          g_modules_discovered = false;

void fail(const char * name, const char * why) {
    std::fprintf(stderr, "%s FATAL seam '%s': %s\n", kLog, name, why);
    std::abort();
}

void fail_module(const char * name, const char * why) {
    std::fprintf(stderr, "%s FATAL module '%s': %s\n", kLog, name ? name : "?", why);
    std::fflush(stderr);
    std::abort();
}

bool trace_enabled() {
    static const bool enabled = herd::seam_trace_enabled();
    return enabled;
}

struct uninstalled_report {
    ~uninstalled_report() {
        const int count = g_seam_count.load(std::memory_order_acquire);
        if (count > 0 && g_install_state.load(std::memory_order_acquire) != kInstallLive) {
            std::fprintf(stderr,
                         "%s WARNING: %d seam(s) registered but never installed; "
                         "this process ran unpatched upstream code\n",
                         kLog, count);
        }
    }
} g_uninstalled_report;

const char * status_name(herd::ModuleStatus status) {
    switch (status) {
    case herd::ModuleStatus::Available: return "available";
    case herd::ModuleStatus::Disabled:  return "disabled";
    case herd::ModuleStatus::Active:    return "active";
    case herd::ModuleStatus::Failed:    return "failed";
    }
    return "unknown";
}

bool same_module(const char * a, const char * b) {
    if (a == nullptr && b == nullptr) {
        return true;
    }
    if (a == nullptr || b == nullptr) {
        return false;
    }
    return std::strcmp(a, b) == 0;
}

RuntimeModule * find_runtime_locked(const char * name) {
    if (!name) {
        return nullptr;
    }
    for (int i = 0; i < g_module_count; ++i) {
        if (g_modules[i].desc && g_modules[i].desc->name &&
            std::strcmp(g_modules[i].desc->name, name) == 0) {
            return &g_modules[i];
        }
    }
    return nullptr;
}

void discover_modules_locked() {
    if (g_modules_discovered) {
        return;
    }
    g_modules_discovered = true;
    g_module_count = 0;
    ::require_section_stride("herd_modules", __start_herd_modules, __stop_herd_modules);
    for (const herd::ModuleDesc * d = __start_herd_modules; d != __stop_herd_modules; ++d) {
        if (!d->name) {
            continue; // the section anchor
        }
        if (find_runtime_locked(d->name)) {
            fail_module(d->name, "duplicate module name in the herd_modules section");
        }
        if (g_module_count >= kMaxModules) {
            fail_module(d->name, "module table full; raise kMaxModules rather than drop a feature");
        }
        RuntimeModule & slot = g_modules[g_module_count++];
        slot.desc = d;
        slot.status = herd::ModuleStatus::Available;
        slot.seams_registered = 0;
        slot.seams_installed = 0;
        slot.selected = false;
    }
}

int count_for(const char * module, bool installed_only) {
    const int count = g_seam_count.load(std::memory_order_acquire);
    int n = 0;
    for (int i = 0; i < count; ++i) {
        if (!same_module(g_seams[i].module, module)) {
            continue;
        }
        if (installed_only && !g_seams[i].installed.load(std::memory_order_acquire)) {
            continue;
        }
        ++n;
    }
    return n;
}

} // namespace

namespace herd {

Seam * add_for(const char * module, const char * name, void * target, void * replace,
               void ** origin, int * hits) {
    if (!name || !target || !replace || !origin) {
        std::fprintf(stderr, "%s add() got a null field for '%s'\n", kLog, name ? name : "?");
        std::abort();
    }
    // The whole registration step is one critical section. Checking a name and
    // then claiming a slot are two observations of the same table.
    registry_guard guard;

    discover_modules_locked();

    if (find(name)) {
        fail(name, "duplicate seam name; one fact has one owner");
    }
    if (g_registration_closed.load(std::memory_order_acquire)) {
        fail(name, "registered after seams were installed; register from a constructor with a "
                   "priority lower than the installer's (102)");
    }
    if (g_seam_count.load(std::memory_order_relaxed) >= kMaxSeams) {
        fail(name, "seam table full; raise kMaxSeams rather than drop a patch");
    }
    // Fill the slot, THEN publish the count. The release store pairs with the
    // acquire load in find(): the entry is visible before the count that
    // announces it. Field by field, not assignment: Seam holds an atomic and is
    // not copy-assignable.
    const int slot = g_seam_count.load(std::memory_order_relaxed);
    Seam & s = g_seams[slot];
    s.name      = name;
    s.target    = target;
    s.replace   = replace;
    s.origin    = origin;
    s.hits      = hits;
    s.installed.store(false, std::memory_order_relaxed);
    s.module    = module;
    g_seam_count.store(slot + 1, std::memory_order_release);
    if (RuntimeModule * owner = find_runtime_locked(module)) {
        ++owner->seams_registered;
    }
    return &s;
}

Seam * add(const char * name, void * target, void * replace, void ** origin, int * hits) {
    return add_for(t_registering_module, name, target, replace, origin, hits);
}

const Seam * find(const char * name) {
    if (!name) {
        return nullptr;
    }
    const int count = g_seam_count.load(std::memory_order_acquire);
    for (int i = 0; i < count; ++i) {
        if (std::strcmp(g_seams[i].name, name) == 0) {
            return &g_seams[i];
        }
    }
    return nullptr;
}

int hits(const char * name) {
    const Seam * s = find(name);
    return (s && s->hits) ? *s->hits : -1;
}

int seam_count_for(const char * module) {
    return count_for(module, false);
}

int seams_installed_for(const char * module) {
    return count_for(module, true);
}

std::vector<const ModuleDesc *> available_modules() {
    registry_guard guard;
    discover_modules_locked();
    std::vector<const ModuleDesc *> out;
    out.reserve(static_cast<std::size_t>(g_module_count));
    for (int i = 0; i < g_module_count; ++i) {
        if (g_modules[i].desc) {
            out.push_back(g_modules[i].desc);
        }
    }
    return out;
}

std::vector<ModuleState> module_states() {
    registry_guard guard;
    discover_modules_locked();
    std::vector<ModuleState> out;
    out.reserve(static_cast<std::size_t>(g_module_count));
    for (int i = 0; i < g_module_count; ++i) {
        const RuntimeModule & m = g_modules[i];
        ModuleState state;
        state.name = m.desc ? m.desc->name : nullptr;
        state.summary = m.desc ? m.desc->summary : nullptr;
        state.status = m.status;
        state.seams_registered = m.seams_registered;
        state.seams_installed = m.seams_installed;
        state.default_enabled = m.desc && m.desc->default_enabled;
        out.push_back(state);
    }
    return out;
}

bool is_module_active(const char * name) {
    registry_guard guard;
    discover_modules_locked();
    const RuntimeModule * m = find_runtime_locked(name);
    return m && m->status == ModuleStatus::Active;
}

std::string format_module_report() {
    const std::vector<ModuleState> states = module_states();
    std::string report;
    if (states.empty()) {
        return "no feature modules in this image\n";
    }
    for (const ModuleState & m : states) {
        const char * name = m.name ? m.name : "?";
        const char * summary = m.summary ? m.summary : "";
        char line[512];
        std::snprintf(line, sizeof(line),
                      "%s  status=%s  default=%s  seams=%d/%d  %s\n",
                      name, status_name(m.status),
                      m.default_enabled ? "on" : "off",
                      m.seams_installed, m.seams_registered, summary);
        report += line;
    }
    return report;
}

namespace {

int install_with_spec(const char * spec) {
    int expected = kInstallIdle;
    if (!g_install_state.compare_exchange_strong(expected, kInstallInstalling,
                                                 std::memory_order_acq_rel,
                                                 std::memory_order_acquire)) {
        if (g_install_state.load(std::memory_order_acquire) == kInstallInstalling) {
            if (t_installing) {
                return g_installed_count.load(std::memory_order_acquire);
            }
            while (g_install_state.load(std::memory_order_acquire) == kInstallInstalling) {
            }
        }
        return g_installed_count.load(std::memory_order_acquire);
    }

    struct installer_mark {
        installer_mark()  { t_installing = true; }
        ~installer_mark() { t_installing = false; }
    } mark;

    std::vector<const ModuleDesc *> discovered;
    {
        registry_guard guard;
        discover_modules_locked();
        discovered.reserve(static_cast<std::size_t>(g_module_count));
        for (int i = 0; i < g_module_count; ++i) {
            if (g_modules[i].desc) {
                discovered.push_back(g_modules[i].desc);
            }
        }
    }

    // Fail-closed retired-switch checks live in preflight and must fire before
    // main even when the module is later left unselected. A binary that asked
    // for a capability the build refuses must abort, not quietly skip the lane.
    for (const ModuleDesc * d : discovered) {
        if (d->preflight) {
            d->preflight();
        }
    }

    std::vector<ModuleGraphNode> graph;
    graph.reserve(discovered.size());
    for (const ModuleDesc * d : discovered) {
        graph.push_back(ModuleGraphNode{d->name, d->requires_, d->default_enabled});
    }
    const SelectionResult selected = resolve_module_selection(graph, spec);
    if (!selected.ok) {
#ifdef HERD_UNAVAILABLE_CUDA_MODULES
        const std::string prefix = "unknown module '";
        if (selected.error.compare(0, prefix.size(), prefix) == 0) {
            const auto end = selected.error.find('\'', prefix.size());
            const std::string name = selected.error.substr(prefix.size(), end - prefix.size());
            const std::string unavailable = "," HERD_UNAVAILABLE_CUDA_MODULES ",";
            if (unavailable.find("," + name + ",") != std::string::npos) {
                std::fprintf(stderr, "%s module '%s' is unavailable on CUDA: HIP-only; CUDA port required\n",
                             kLog, name.c_str());
                std::fflush(stderr);
                std::abort();
            }
        }
#endif
        std::fprintf(stderr, "%s module selection failed: %s\n", kLog, selected.error.c_str());
        std::fflush(stderr);
        std::abort();
    }

    std::vector<RuntimeModule *> order;
    order.reserve(selected.ordered_modules.size());
    {
        registry_guard guard;
        for (int i = 0; i < g_module_count; ++i) {
            g_modules[i].selected = false;
            g_modules[i].status = ModuleStatus::Disabled;
        }
        for (const std::string & name : selected.ordered_modules) {
            RuntimeModule * m = find_runtime_locked(name.c_str());
            if (!m) {
                fail_module(name.c_str(), "selected by the resolver but missing from the image");
            }
            m->selected = true;
            m->status = ModuleStatus::Available;
            order.push_back(m);
        }
    }

    for (RuntimeModule * m : order) {
        const ModuleDesc * d = m->desc;
        if (!d->register_seams) {
            continue;
        }
        t_registering_module = d->name;
        const int rc = d->register_seams();
        t_registering_module = nullptr;
        if (rc < 0) {
            {
                registry_guard guard;
                m->status = ModuleStatus::Failed;
            }
            std::fprintf(stderr,
                         "%s FATAL module '%s': register_seams returned %d\n",
                         kLog, d->name, rc);
            std::fflush(stderr);
            std::abort();
        }
    }

    int from_section = 0;
    ::require_section_stride("herd_seams", __start_herd_seams, __stop_herd_seams);
    for (const SeamDesc * d = __start_herd_seams; d != __stop_herd_seams; ++d) {
        if (!d->name) {
            continue;
        }
        // A static seam belonging to a module that was not selected is present
        // in the image and stays unhooked. A null owner is a standalone seam
        // (tests, the probe) and always installs. A non-null owner that matches
        // no ModuleDesc is not "standalone": HERD_MODULE_SEAM named a feature
        // that was never linked, and installing it would ignore the spec.
        if (d->module != nullptr && d->module[0] != '\0') {
            registry_guard guard;
            const RuntimeModule * owner = find_runtime_locked(d->module);
            if (owner == nullptr) {
                std::fprintf(stderr,
                             "%s FATAL seam '%s' @ %p claims module '%s', which has "
                             "no descriptor in herd_modules\n",
                             kLog, d->name, d->target, d->module);
                std::fflush(stderr);
                std::abort();
            }
            if (!owner->selected) {
                continue;
            }
        }
        static_cast<void>(add_for(d->module, d->name, d->target, d->replace, d->origin, d->hits));
        ++from_section;
    }

    int registered = 0;
    {
        registry_guard guard;
        registered = g_seam_count.load(std::memory_order_acquire);
        // Closed even when registered is zero. A later constructor must not be
        // able to append a seam that nothing will hook.
        g_registration_closed.store(true, std::memory_order_release);
    }

    if (registered == 0) {
        if (trace_enabled()) {
            std::fprintf(stderr, "%s no seams in this image; nothing to install\n", kLog);
        }
        for (RuntimeModule * m : order) {
            {
                registry_guard guard;
                m->status = ModuleStatus::Active;
            }
            if (m->desc->on_loaded) {
                m->desc->on_loaded();
            }
        }
        g_installed_count.store(0, std::memory_order_release);
        g_install_state.store(kInstallLive, std::memory_order_release);
        return 0;
    }

    int installed_count = 0;
    for (int i = 0; i < registered; ++i) {
        Seam & s = g_seams[i];
        if (s.installed.load(std::memory_order_acquire)) {
            continue;
        }
        // Dynamic add_for("name", ...) is allowed to tag a seam that has no
        // ModuleDesc: the registry test does exactly that, and the tag is only
        // a query key. A static HERD_MODULE_SEAM with an unknown owner already
        // aborted while the section was walked, so this loop only skips owners
        // that exist and were not selected.
        if (s.module != nullptr && s.module[0] != '\0') {
            registry_guard guard;
            const RuntimeModule * owner = find_runtime_locked(s.module);
            if (owner && !owner->selected) {
                continue;
            }
        }
        // Chain any later selected seams sharing the same target address before
        // invoking DobbyHook once for the whole chain, so independent features
        // hooking the same upstream symbol (e.g. Qwen4::~Qwen4) never collide.
        int chain[kMaxSeams];
        int chain_len = 0;
        chain[chain_len++] = i;
        for (int j = i + 1; j < registered; ++j) {
            Seam & next = g_seams[j];
            if (next.target != s.target || next.installed.load(std::memory_order_acquire)) {
                continue;
            }
            if (next.module != nullptr && next.module[0] != '\0') {
                registry_guard guard;
                const RuntimeModule * owner = find_runtime_locked(next.module);
                if (owner && !owner->selected) {
                    continue;
                }
            }
            for (int k = 0; k < chain_len; ++k) {
                if (g_seams[chain[k]].replace == next.replace) {
                    fail(next.name, "duplicate replacement on the same target address");
                }
            }
            chain[chain_len++] = j;
        }
        for (int k = 0; k + 1 < chain_len; ++k) {
            *g_seams[chain[k]].origin = g_seams[chain[k + 1]].replace;
        }
        Seam & tail = g_seams[chain[chain_len - 1]];
        const int rc = DobbyHook(s.target, s.replace, tail.origin);
        if (rc != 0 || !tail.origin || !*tail.origin) {
            fail(s.name, "DobbyHook failed; upstream symbol moved or TU was inlined");
        }
        for (int k = 0; k < chain_len; ++k) {
            Seam & member = g_seams[chain[k]];
            member.installed.store(true, std::memory_order_release);
            ++installed_count;
            if (member.module != nullptr) {
                registry_guard guard;
                if (RuntimeModule * owner = find_runtime_locked(member.module)) {
                    ++owner->seams_installed;
                }
            }
            // Published per hook, not once at the end: a hook installed earlier in
            // this loop is live NOW, and its replacement can run during a later
            // hook's Dobby call. A zero answer there would be a lie.
            g_installed_count.store(installed_count, std::memory_order_release);
            if (trace_enabled()) {
                std::fprintf(stderr, "%s seam '%s' @ %p%s%s%s\n", kLog, member.name, member.target,
                             member.module ? " module=" : "", member.module ? member.module : "",
                             chain_len > 1 ? " (chained)" : "");
            }
        }
    }

    for (RuntimeModule * m : order) {
        {
            registry_guard guard;
            m->status = ModuleStatus::Active;
        }
        if (m->desc->on_loaded) {
            m->desc->on_loaded();
        }
    }

    g_installed_count.store(installed_count, std::memory_order_release);
    g_install_state.store(kInstallLive, std::memory_order_release);
    if (trace_enabled()) {
        std::fprintf(stderr, "%s %d seam(s) live (%d from the herd_seams section)\n",
                     kLog, installed_count, from_section);
    }
    return installed_count;
}

} // namespace

int install_all() {
    const char * env = std::getenv("HERD_MODULES");
    if (env && env[0] != '\0') {
        return install_with_spec(env);
    }
    return install_with_spec(nullptr);
}

int load_modules(const char * spec) {
    return install_with_spec(spec);
}

int load_modules(const std::vector<std::string> & names) {
    if (names.empty()) {
        return install_with_spec("none");
    }
    std::string spec;
    for (std::size_t i = 0; i < names.size(); ++i) {
        if (i != 0) {
            spec += ',';
        }
        spec += names[i];
    }
    return install_with_spec(spec.c_str());
}

void * resolve_in(const char * image, const char * symbol) {
    return DobbySymbolResolver(image, symbol);
}

void * resolve(const char * symbol) {
    return DobbySymbolResolver(nullptr, symbol);
}

} // namespace herd

// ---------------------------------------------------------------------------
// Auto-install. Priority 102, not 101: feature modules no longer register from
// their own constructors. The one installer discovers ModuleDesc entries, runs
// every preflight, registers the selected set, then hooks. 102 still runs
// before every ordinary dynamic initializer (65535) and before main().
//
// HERD_NO_AUTOLOAD=1 keeps the seams out, for a test that needs the registry
// still open when main() starts. HERD_MODULES selects which compiled modules
// that auto-install actually arms (default: each module's default_enabled).
// ---------------------------------------------------------------------------
#if !defined(HERD_NO_AUTOLOAD)
__attribute__((constructor(102))) static void herd_autoload() {
    if (std::getenv("HERD_NO_AUTOLOAD") != nullptr) {
        return;
    }
    herd::install_all();
}
#endif
