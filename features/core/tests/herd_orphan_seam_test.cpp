// A static HERD_MODULE_SEAM that names a module with no ModuleDesc must abort.
//
// This is its own binary. The descriptor is in the image, so any successful
// install_all() in the parent would abort before a child could be observed.
// The test runs with HERD_NO_AUTOLOAD=1, so constructor(102) returns before it
// installs and the child can walk the section itself.
#include <herd/module.hpp>
#include <herd/patch.hpp>

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstring>

#if defined(__linux__)
#include <sys/prctl.h>
#endif
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

extern "C" __attribute__((noinline)) void herd_orphan_target(void) {
    volatile int acc = 1;
    acc = acc * 3 + 1;
    static_cast<void>(acc);
}

extern "C" __attribute__((noinline)) void herd_orphan_replace(void) {
    static_cast<void>(0);
}

void (*g_orphan_origin)(void) = nullptr;
int g_orphan_hits = 0;

HERD_MODULE_SEAM(orphan, "module-not-in-image", "orphan.seam",
                 &herd_orphan_target, &herd_orphan_replace, &g_orphan_origin, &g_orphan_hits)

int main() {
    const pid_t child = fork();
    if (child < 0) {
        std::fprintf(stderr, "FAIL: fork: %s\n", std::strerror(errno));
        return 1;
    }
    if (child == 0) {
        rlimit no_core{0, 0};
        static_cast<void>(setrlimit(RLIMIT_CORE, &no_core));
#if defined(__linux__)
        static_cast<void>(prctl(PR_SET_DUMPABLE, 0));
#endif
        // "none" ignores an inherited HERD_MODULES, so a selection abort cannot
        // be mistaken for the missing-descriptor abort under test.
        herd::load_modules("none");
        _exit(0);
    }
    int status = 0;
    if (waitpid(child, &status, 0) != child) {
        std::fprintf(stderr, "FAIL: waitpid: %s\n", std::strerror(errno));
        return 1;
    }
    if (WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT) {
        std::fprintf(stderr, "orphan seam: missing module descriptor aborts\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL: expected SIGABRT, status=%d\n", status);
    return 1;
}
