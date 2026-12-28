// The seam registry and installer under real concurrency, with real hooks.
//
// Two promises are made by <herd/patch.hpp>, and each had a race behind it:
//
//   1. add() is public. Two registrars running together could both pass the
//      duplicate check and both claim one slot, and the slot count could be
//      published before the slot was written.
//
//   2. install_all() is idempotent, and is called both from constructor(102)
//      and from callers that run later. Two callers entering together must not
//      both run the DobbyHook loop.
//
// Every seam here targets a REAL function, so Dobby actually patches code.
// This binary runs with HERD_NO_AUTOLOAD=1 so the registry is still open
// when main() starts; the gate is the run-time environment, not a compile flag.
//
// One abort contract is claimed from a child, because abort() leaves nothing
// to assert on in-process: add() after installation. A static seam whose
// module string matches no ModuleDesc is a separate binary (herd-orphan-seam-test):
// this image's install_all() must succeed, so that descriptor cannot live here.
#include <herd/patch.hpp>

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <csignal>
#if defined(__linux__)
#include <sys/prctl.h>
#endif
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

int failures = 0;

void check(bool condition, const std::string & what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

#define HERD_TEST_TARGET(N, MUL, ADD)                                            \
    extern "C" __attribute__((noinline)) int herd_reg_target_##N(int v) {        \
        volatile int acc = v;                                                    \
        for (int i = 0; i < 4; ++i) { acc = acc * (MUL) + (ADD); }               \
        return acc;                                                              \
    }
HERD_TEST_TARGET(0, 3, 1)
HERD_TEST_TARGET(1, 5, 2)
HERD_TEST_TARGET(2, 7, 3)
HERD_TEST_TARGET(3, 11, 4)
HERD_TEST_TARGET(4, 13, 5)
HERD_TEST_TARGET(5, 17, 6)
HERD_TEST_TARGET(6, 19, 7)
HERD_TEST_TARGET(7, 23, 8)
HERD_TEST_TARGET(8, 29, 9)
HERD_TEST_TARGET(9, 31, 10)
HERD_TEST_TARGET(10, 37, 11)
HERD_TEST_TARGET(11, 41, 12)
HERD_TEST_TARGET(12, 43, 13)
HERD_TEST_TARGET(13, 47, 14)
HERD_TEST_TARGET(14, 53, 15)
HERD_TEST_TARGET(15, 59, 16)
#undef HERD_TEST_TARGET

extern "C" __attribute__((noinline)) int herd_reg_dispatch_target(int v) {
    volatile int acc = v;
    for (int i = 0; i < 4; ++i) {
        acc = acc * 3 + 1;
    }
    return acc * 0 + 7 + v;
}

extern "C" __attribute__((noinline)) int herd_reg_chained_target(int v) {
    volatile int acc = v;
    for (int i = 0; i < 4; ++i) {
        acc = acc * 5 + 2;
    }
    return acc * 0 + 11 + v;
}

using target_fn = int (*)(int);

constexpr int kRegistrars = 16;

target_fn g_target[kRegistrars];

target_fn g_orig = nullptr;
std::atomic<int> g_replacement_calls{0};

target_fn g_chain_orig_a = nullptr;
target_fn g_chain_orig_b = nullptr;
std::atomic<int> g_chain_calls_a{0};
std::atomic<int> g_chain_calls_b{0};

extern "C" __attribute__((noinline)) int herd_reg_chain_a(int v) {
    g_chain_calls_a.fetch_add(1, std::memory_order_relaxed);
    return g_chain_orig_a ? g_chain_orig_a(v) + 100 : -1;
}

extern "C" __attribute__((noinline)) int herd_reg_chain_b(int v) {
    g_chain_calls_b.fetch_add(1, std::memory_order_relaxed);
    return g_chain_orig_b ? g_chain_orig_b(v) + 2000 : -1;
}

std::atomic<bool> g_ask_installer{false};
int g_asked_count = -1;

extern "C" __attribute__((noinline)) int herd_reg_replacement(int v) {
    g_replacement_calls.fetch_add(1, std::memory_order_relaxed);
    if (g_ask_installer.exchange(false, std::memory_order_acq_rel)) {
        g_asked_count = herd::install_all();
    }
    return g_orig ? g_orig(v) + 1000 : -1;
}

extern "C" __attribute__((noinline)) int herd_reg_idle(int v) {
    volatile int acc = v;
    for (int i = 0; i < 2; ++i) {
        acc = acc + 1;
    }
    return acc * 0;
}

char   g_names[kRegistrars][40];
void * g_origin[kRegistrars] = {};
herd::Seam * g_seam[kRegistrars] = {};
std::atomic<bool> g_go{false};

void registrar(int index) {
    while (!g_go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    g_seam[index] = herd::add(g_names[index],
                              reinterpret_cast<void *>(g_target[index]),
                              reinterpret_cast<void *>(&herd_reg_idle),
                              &g_origin[index], nullptr);
}

// A feature that exists only so the query API has a ModuleDesc to report.
// Its seam is registered dynamically, tagged by add() via t_registering_module.
int g_owned_hits = 0;
void (*g_owned_origin)(void) = nullptr;
extern "C" __attribute__((noinline)) void herd_owned_target(void) {
    volatile int acc = 1;
    for (int i = 0; i < 8; ++i) {
        acc = acc * 3 + 1;
    }
    static_cast<void>(acc);
}
extern "C" __attribute__((noinline)) void herd_owned_replace(void) {
    ++g_owned_hits;
    if (g_owned_origin) {
        g_owned_origin();
    }
}

int register_probe_module() {
    if (!herd::add("registry.test.owned",
                   reinterpret_cast<void *>(&herd_owned_target),
                   reinterpret_cast<void *>(&herd_owned_replace),
                   reinterpret_cast<void **>(&g_owned_origin),
                   nullptr)) {
        return -1;
    }
    return 0;
}

int g_loaded_calls = 0;
void note_loaded() {
    ++g_loaded_calls;
}

const char * kProbeRequires[] = {nullptr};

extern "C" __attribute__((noinline)) void herd_orphan_target(void) {
    volatile int acc = 1;
    acc = acc * 3 + 1;
    static_cast<void>(acc);
}
extern "C" __attribute__((noinline)) void herd_orphan_replace(void) {
    static_cast<void>(0);
}

bool child_aborts(void (*body)()) {
    const pid_t child = fork();
    if (child < 0) {
        std::fprintf(stderr, "FAIL: fork: %s\n", std::strerror(errno));
        ++failures;
        return false;
    }
    if (child == 0) {
        rlimit no_core{0, 0};
        static_cast<void>(setrlimit(RLIMIT_CORE, &no_core));
#if defined(__linux__)
        static_cast<void>(prctl(PR_SET_DUMPABLE, 0));
#endif
        body();
        _exit(0);
    }
    int status = 0;
    if (waitpid(child, &status, 0) != child) {
        std::fprintf(stderr, "FAIL: waitpid: %s\n", std::strerror(errno));
        ++failures;
        return false;
    }
    return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
}

void late_add() {
    void * unused_origin = nullptr;
    herd::add("registry.test.too_late",
              reinterpret_cast<void *>(&herd_orphan_target),
              reinterpret_cast<void *>(&herd_orphan_replace),
              &unused_origin, nullptr);
}

} // namespace

HERD_MODULE(registry_probe, "registry-probe", "registry test module",
            kProbeRequires, false, nullptr, register_probe_module, note_loaded)

int main() {
    check(herd::available_modules().size() == 1, "the image carries the probe module");
    check(!herd::is_module_active("registry-probe"),
          "a module is not active before install");
    const std::string before = herd::format_module_report();
    check(before.find("registry-probe") != std::string::npos,
          "the report names the compiled module");
    check(before.find("disabled") != std::string::npos ||
              before.find("available") != std::string::npos,
          "the report names a status before install");

    g_target[0]  = &herd_reg_target_0;
    g_target[1]  = &herd_reg_target_1;
    g_target[2]  = &herd_reg_target_2;
    g_target[3]  = &herd_reg_target_3;
    g_target[4]  = &herd_reg_target_4;
    g_target[5]  = &herd_reg_target_5;
    g_target[6]  = &herd_reg_target_6;
    g_target[7]  = &herd_reg_target_7;
    g_target[8]  = &herd_reg_target_8;
    g_target[9]  = &herd_reg_target_9;
    g_target[10] = &herd_reg_target_10;
    g_target[11] = &herd_reg_target_11;
    g_target[12] = &herd_reg_target_12;
    g_target[13] = &herd_reg_target_13;
    g_target[14] = &herd_reg_target_14;
    g_target[15] = &herd_reg_target_15;

    for (int i = 0; i < kRegistrars; ++i) {
        std::snprintf(g_names[i], sizeof(g_names[i]), "registry.test.%02d", i);
    }
    std::vector<std::thread> workers;
    workers.reserve(kRegistrars);
    for (int i = 0; i < kRegistrars; ++i) {
        workers.emplace_back(registrar, i);
    }
    g_go.store(true, std::memory_order_release);
    for (auto & w : workers) {
        w.join();
    }

    for (int i = 0; i < kRegistrars; ++i) {
        const herd::Seam * entry = herd::find(g_names[i]);
        if (!entry) {
            std::fprintf(stderr, "FAIL: '%s' was lost by concurrent registration\n", g_names[i]);
            ++failures;
            continue;
        }
        if (g_seam[i] != entry) {
            std::fprintf(stderr, "FAIL: '%s' was handed the slot of '%s'; one entry, two owners\n",
                         g_names[i], g_seam[i] ? g_seam[i]->name : "?");
            ++failures;
        }
        check(entry->module == nullptr, "add() outside a module leaves the owner unset");
    }
    check(herd::seam_count_for(nullptr) == kRegistrars,
          "standalone seams are counted under a null owner");

    const int baseline = herd_reg_dispatch_target(7);
    check(baseline == 14, "the dedicated target is the function this test thinks it is");

    [[maybe_unused]] herd::Seam * dispatch_seam =
        herd::add_for("standalone",
                      "registry.test.hooked",
                      reinterpret_cast<void *>(&herd_reg_dispatch_target),
                      reinterpret_cast<void *>(&herd_reg_replacement),
                      reinterpret_cast<void **>(&g_orig), nullptr);
    [[maybe_unused]] herd::Seam * chain_a =
        herd::add_for("standalone",
                      "registry.test.chain_a",
                      reinterpret_cast<void *>(&herd_reg_chained_target),
                      reinterpret_cast<void *>(&herd_reg_chain_a),
                      reinterpret_cast<void **>(&g_chain_orig_a), nullptr);
    [[maybe_unused]] herd::Seam * chain_b =
        herd::add_for("standalone",
                      "registry.test.chain_b",
                      reinterpret_cast<void *>(&herd_reg_chained_target),
                      reinterpret_cast<void *>(&herd_reg_chain_b),
                      reinterpret_cast<void **>(&g_chain_orig_b), nullptr);
    check(herd::seam_count_for("standalone") == 3,
          "add_for records the explicit owner before install");

    constexpr int kInstallers = 4;
    std::atomic<bool> install_go{false};
    int results[kInstallers] = {};
    std::vector<std::thread> installers;
    installers.reserve(kInstallers);
    for (int i = 0; i < kInstallers; ++i) {
        installers.emplace_back([&, i] {
            while (!install_go.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            // "none" would skip the probe module. Default leaves it unselected
            // too (default_enabled is false) and still installs standalone seams.
            results[i] = herd::install_all();
        });
    }
    install_go.store(true, std::memory_order_release);
    for (auto & t : installers) {
        t.join();
    }

    check(results[0] >= kRegistrars + 1, "installation found every registered seam");
    for (int i = 1; i < kInstallers; ++i) {
        if (results[i] != results[0]) {
            std::fprintf(stderr,
                         "FAIL: installer %d reported %d seam(s), installer 0 reported %d\n",
                         i, results[i], results[0]);
            ++failures;
        }
    }
    check(herd::install_all() == results[0], "install_all is idempotent after completion");
    check(herd::load_modules("registry-probe") == results[0],
          "a second load entry is the same no-op");

    const int hooked = herd_reg_dispatch_target(7);
    check(hooked == baseline + 1000,
          "a call reaches the replacement and the trampoline reaches the original");
    check(g_replacement_calls.load() == 1,
          "one call dispatched exactly one replacement; a doubled install would recurse "
          "through two trampolines instead of returning");

    const int again = herd_reg_dispatch_target(9);
    check(again == 16 + 1000, "the hook stays in force for later calls");
    check(g_replacement_calls.load() == 2, "each call dispatches exactly once");

    const herd::Seam * hooked_seam = herd::find("registry.test.hooked");
    check(hooked_seam != nullptr, "the hooked seam is findable");
    if (hooked_seam) {
        check(hooked_seam->installed.load(), "the hooked seam reports installed");
        check(hooked_seam->module && std::strcmp(hooked_seam->module, "standalone") == 0,
              "add_for kept the owner through installation");
    }
    check(herd::seams_installed_for("standalone") == 3,
          "the owned standalone seams count as installed");

    const int chained = herd_reg_chained_target(7);
    check(chained == 18 + 100 + 2000,
          "chained hooks on one target dispatch sequentially to the original");
    check(g_chain_calls_a.load() == 1 && g_chain_calls_b.load() == 1,
          "one call on a chained target dispatches each member once");

    g_ask_installer.store(true, std::memory_order_release);
    const int after_reentry = herd_reg_dispatch_target(5);
    check(after_reentry == 12 + 1000, "the re-entrant call still dispatched normally");
    check(g_asked_count == results[0],
          "a replacement asking how much is installed is told the live count, not a stale one");

    // The probe module is default-off, so install_all() must not have armed it.
    check(!herd::is_module_active("registry-probe"),
          "a default-off module stays inactive under install_all()");
    check(g_loaded_calls == 0, "on_loaded does not run for an unselected module");
    check(herd::seam_count_for("registry-probe") == 0,
          "an unselected module does not register its seams");

    check(child_aborts(late_add),
          "add() after installation aborts");

    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::fprintf(stderr,
                 "registry: %d concurrent registrations, %d concurrent installers, "
                 "one dispatch chain\n", kRegistrars, kInstallers);
    return 0;
}
