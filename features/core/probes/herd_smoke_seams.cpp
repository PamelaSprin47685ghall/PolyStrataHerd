// herd_smoke_seams.cpp — the opt-in probe translation unit.
//
// Compiled only into herd-probe, with HERD_PROBE_MAIN defined here and nowhere
// else. It includes no upstream header: the three seam targets are this file's
// own out-of-line functions, so the probe exercises the runtime that ships (the
// descriptor walk, the symbol resolver, the trampoline, and the idempotent
// installer) without linking a product or knowing what upstream it sits on.
#include <herd/env.hpp>
#include <herd/patch.hpp>

#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr const char* kLog = "[herd]";

bool trace_enabled() {
    static const bool enabled = herd::seam_trace_enabled();
    return enabled;
}

// Written by a replacement that is reached through a Dobby trampoline, read by
// main() and by herd::hits(). Within one translation unit the optimiser sees
// every static call site of the stand-in bodies, proves those bodies never touch
// these variables, and is then free to fold the reads and drop the stores: a
// `g_devices_delta = 100000` before the call vanished, and the replacement read
// zero. Volatile-qualified accessors keep the writes and reads the program says
// it makes, without changing the descriptor ABI (`Seam::hits` stays `int *`).
int    g_init_hits     = 0;
int    g_free_hits     = 0;
int    g_devices_hits  = 0;

volatile int    * const v_init_hits     = &g_init_hits;
volatile int    * const v_free_hits     = &g_free_hits;
volatile int    * const v_devices_hits  = &g_devices_hits;

// The delta is the one value the probe *writes* in main() and *reads* inside a
// replacement reached through a Dobby trampoline. Within a translation unit the
// optimiser sees every static call site of the stand-in and can prove that body
// never touches a file-scope static, so it folds the read and sinks the store:
// a plain `g_devices_delta = 100000` before the call was measured as 0 inside
// the replacement. An atomic is a compiler barrier for exactly this reason, so
// the store the program wrote is the load the replacement sees.
std::atomic<std::size_t> g_devices_delta{0};

void   (*g_orig_init)(void)      = nullptr;
void   (*g_orig_free)(void)      = nullptr;
size_t (*g_orig_devices)(void)   = nullptr;

} // namespace

// The probe's stand-ins: out-of-line, addressable, and never inlined, so the
// trampoline has a real body to call through. The file-local `herdprobe` is the
// resolver's control: Itanium ABI mangles `static int herdprobe(int)` as
// _ZL9herdprobei, and a resolver that cannot see file-local symbols fails here.
#if defined(__GNUC__) || defined(__clang__)
#define HERD_PROBE_NOINLINE __attribute__((noinline))
#define HERD_PROBE_SINK() asm volatile("")
#else
#define HERD_PROBE_NOINLINE
#define HERD_PROBE_SINK() ((void)0)
#endif

// The stand-ins carry C linkage on purpose. The seam descriptor names a target
// by its emitted symbol name, and the resolver looks that name up in the image
// symbol table: a C++ definition would be mangled (`_Z15herd_probe_initv`) and
// the lookup would miss even though the function is linked. C++ linkage here
// bought nothing — the probe never overloads its stand-ins.
extern "C" {

// Sized on purpose. A trampoline relocates the first instructions of the entry,
// and a three-byte `return 1` body has no prologue to move: the patch either
// aborts or the relocated window runs past the function. The stand-ins therefore
// do a little real work, so their entry looks like a function worth hooking.
static volatile int g_probe_sink;

HERD_PROBE_NOINLINE void herd_probe_init(void) {
    for (int i = 0; i < 4; ++i) {
        g_probe_sink = g_probe_sink + i;
    }
    HERD_PROBE_SINK();
}

HERD_PROBE_NOINLINE void herd_probe_free(void) {
    for (int i = 0; i < 4; ++i) {
        g_probe_sink = g_probe_sink - i;
    }
    HERD_PROBE_SINK();
}

HERD_PROBE_NOINLINE size_t herd_probe_devices(void) {
    for (int i = 0; i < 4; ++i) {
        g_probe_sink = g_probe_sink + i;
    }
    HERD_PROBE_SINK();
    return 1;
}

} // extern "C"

static int herdprobe(int value) {
    return value + 1;
}

// A product calls a patched entry it cannot see into. A direct call here lets
// the optimiser prove this body returns a constant and use that constant instead
// of what the trampoline returned — measured: the replacement logged
// `delta=100000` and returned 100001 while the caller saw 1. Calling through a
// volatile pointer load removes that visibility, which is what the probe means.
size_t (*volatile p_devices)(void) = &herd_probe_devices;

namespace {

void herd_backend_init(void) {
    *v_init_hits = *v_init_hits + 1;
    if (trace_enabled()) {
        std::fprintf(stderr, "%s herd_probe_init intercepted\n", kLog);
    }
    g_orig_init();
}

void herd_backend_free(void) {
    *v_free_hits = *v_free_hits + 1;
    if (trace_enabled()) {
        std::fprintf(stderr, "%s herd_probe_free intercepted\n", kLog);
    }
    g_orig_free();
}

size_t herd_max_devices(void) {
    *v_devices_hits = *v_devices_hits + 1;
    const std::size_t delta = g_devices_delta.load(std::memory_order_acquire);
    if (trace_enabled()) {
        std::fprintf(stderr, "%s herd_probe_devices intercepted: delta=%zu (at %p)\n",
                     kLog, delta, static_cast<const void *>(&g_devices_delta));
    }
    return g_orig_devices() + delta;
}

} // namespace

HERD_MODULE(probe, "probe", "Constructor telemetry fixture", nullptr, true, nullptr, nullptr, nullptr)

HERD_MODULE_SEAM(probe_init, "probe", "herd_probe_init", &herd_probe_init, &herd_backend_init,
          &g_orig_init, &g_init_hits)
HERD_MODULE_SEAM(probe_free, "probe", "herd_probe_free", &herd_probe_free, &herd_backend_free,
          &g_orig_free, &g_free_hits)
HERD_SEAM(probe_devices, "herd_probe_devices", &herd_probe_devices, &herd_max_devices,
          &g_orig_devices, &g_devices_hits)

int main() {
#ifdef HERD_PROBE_MAIN
    int resolver_failures = 0;
    if (herd::resolve("herd_probe_init") != herd::raw(&herd_probe_init)) {
        std::fprintf(stderr, "probe FAIL: resolver returned %p, linked address is %p\n",
                     herd::resolve("herd_probe_init"), herd::raw(&herd_probe_init));
        ++resolver_failures;
    }
    if (herd::resolve("herd_no_such_symbol_exists_") != nullptr) {
        std::fprintf(stderr, "probe FAIL: resolver invented an address for an absent symbol\n");
        ++resolver_failures;
    }
#if defined(__GNUC__) || defined(__clang__)
    if (herd::resolve("_ZL9herdprobei") != herd::raw(&herdprobe)) {
        std::fprintf(stderr, "probe FAIL: file-local static not resolved by mangled name\n");
        ++resolver_failures;
    }
#endif
    if (resolver_failures) {
        return 1;
    }

    if (herd::seams_installed_for("probe") != 2 || herd::seams_installed_for(nullptr) != 1) {
        std::fprintf(stderr, "probe FAIL: main did not observe all three auto-installed seams\n");
        return 1;
    }

    const int installed = herd::install_all();
    const int again     = herd::install_all();
    if (installed != 3 || again != installed) {
        std::fprintf(stderr, "probe FAIL: installed %d seams (%d on second call), expected 3 and 3\n",
                     installed, again);
        return 1;
    }

    int failures = 0;

    herd_probe_init();

    g_devices_delta.store(100000, std::memory_order_release);
    const size_t with_delta = p_devices();
    g_devices_delta.store(0, std::memory_order_release);
    const size_t baseline = p_devices();

    herd_probe_free();

    // herd::hits() is the public reader; the volatile counters are the same
    // objects the replacements write, so disagreement between them would mean
    // the registry lost an entry, not that the hook failed. Print both.
    for (const char * name : {"herd_probe_init", "herd_probe_free", "herd_probe_devices"}) {
        std::fprintf(stderr, "probe: find(%s)=%p hits=%d\n", name,
                     static_cast<const void *>(herd::find(name)), herd::hits(name));
    }
    const int init_hits = *v_init_hits;
    const int free_hits = *v_free_hits;
    const int dev_hits  = *v_devices_hits;

    std::fprintf(stderr, "probe: hits init=%d free=%d devices=%d baseline=%zu delta=%zu\n",
                 init_hits, free_hits, dev_hits, baseline, with_delta);
    if (init_hits != 1) {
        std::fprintf(stderr, "probe FAIL: herd_probe_init hits=%d\n", init_hits);
        ++failures;
    }
    if (free_hits != 1) {
        std::fprintf(stderr, "probe FAIL: herd_probe_free hits=%d\n", free_hits);
        ++failures;
    }
    if (dev_hits != 2) {
        std::fprintf(stderr, "probe FAIL: herd_probe_devices hits=%d\n", dev_hits);
        ++failures;
    }
    if (baseline == 0) {
        std::fprintf(stderr, "probe FAIL: original herd_probe_devices() returned 0; original body not called\n");
        ++failures;
    }
    if (with_delta != baseline + 100000) {
        std::fprintf(stderr, "probe FAIL: replacement value not observed\n");
        ++failures;
    }
    if (failures) {
        return 1;
    }

#if defined(__GNUC__) || defined(__clang__)
    if (herd::resolve("_ZL9herdprobei") != herd::raw(&herdprobe)) {
        std::fprintf(stderr, "probe FAIL: resolver stopped working after seams were installed\n");
        return 1;
    }
#endif

    const auto modules = herd::module_states();
    if (modules.size() != 1 || modules[0].status != herd::ModuleStatus::Active ||
        modules[0].seams_installed != 2 || modules[0].seams_registered != 2) {
        std::fprintf(stderr, "probe FAIL: unnamed anchor or incorrect named module telemetry\n");
        return 1;
    }
    std::fprintf(stderr, "probe OK: 3 seams live, probe bodies run underneath\n");
    return 0;
#else
    return 0;
#endif
}
