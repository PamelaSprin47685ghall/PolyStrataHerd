#include "hook_pad.hpp"

#include <csignal>
#include <cstdint>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

namespace gm = herd::grouped_moe;

// Canonical Engine::lin_pair at 0x14ab0f0 through the final stack argument
// load (0x14ab12d). Substitute a return body that checks the relocated
// prologue and the SysV register and stack arguments without an Engine.
#define FIXTURE(name, pad) \
    ".pushsection .text\n.p2align 5\n.globl " #name "\n.type " #name ",@function\n" #name ":\n" pad "\n" \
    ".byte 0x41,0x57,0x49,0x89,0xf2,0x4d,0x89,0xc3,0x41,0x56,0x4d,0x89,0xce,0x41,0x55,0x49,0x89,0xcd\n" \
    ".byte 0x41,0x54,0x55,0x48,0x89,0xd5,0x53,0x48,0x89,0xfb,0x48,0x83,0xec,0x18,0x8b,0x7e,0x08\n" \
    ".byte 0x44,0x8b,0x64,0x24,0x50,0x4c,0x8b,0x7c,0x24,0x58\n" \
    "lea (%rbx,%rdi), %rax\nadd %r10,%rax\nadd %rbp,%rax\nadd %r13,%rax\nadd %r11,%rax\n" \
    "add %r14,%rax\nadd %r12,%rax\nadd %r15,%rax\nadd $24,%rsp\n" \
    "pop %rbx\npop %rbp\npop %r12\npop %r13\npop %r14\npop %r15\nret\n" \
    ".size " #name ", .-" #name "\n.popsection\n"
asm(FIXTURE(gcc_pair, ".fill 16,1,0x90")
    FIXTURE(clang_pair, ".byte 0x66,0x66,0x66,0x66,0x66,0x2e,0x66,0x0f,0x1f,0x84,0x00,0x00,0x02,0x00,0x00,0x90")
    FIXTURE(unknown_pair, ".fill 15,1,0x90\n.byte 0xcc"));
#undef FIXTURE

struct Weight { uint64_t data; uint32_t type; };
using U = uintptr_t;
using Pair = U (*)(U, const Weight*, U, U, U, U, int, U);
extern "C" U gcc_pair(U, const Weight*, U, U, U, U, int, U);
extern "C" U clang_pair(U, const Weight*, U, U, U, U, int, U);
extern "C" U unknown_pair(U, const Weight*, U, U, U, U, int, U);

Pair original;
U replacement(U a, const Weight* b, U c, U d, U e, U f, int rows, U q) {
    return original(a, b, c, d, e, f, rows, q) + 71;
}

bool exercise(Pair entry, const char* name) {
    const Weight w{999, 89};
    const U want = reinterpret_cast<U>(&w) + 89 + 1 + 3 + 5 + 7 + 11 + 13 + 17;
    if (entry(1, &w, 3, 5, 7, 11, 13, 17) != want) return false;
    void* target = reinterpret_cast<void*>(entry);
    gm::prepare_hook_pad(target, name, true);
    void* trampoline = nullptr;
    if (DobbyHook(target, reinterpret_cast<void*>(&replacement), &trampoline) != 0 || !trampoline) return false;
    original = reinterpret_cast<Pair>(trampoline);
    return original(1, &w, 3, 5, 7, 11, 13, 17) == want && entry(1, &w, 3, 5, 7, 11, 13, 17) == want + 71;
}

int main() {
    const rlimit no_core{0, 0};
    if (setrlimit(RLIMIT_CORE, &no_core) != 0) return 1;
    const pid_t child = fork();
    if (child < 0) return 1;
    if (child == 0) {
        gm::prepare_hook_pad(reinterpret_cast<void*>(&unknown_pair), "unknown fixture", true);
        _exit(1);
    }
    int status;
    if (waitpid(child, &status, 0) != child || !WIFSIGNALED(status) || WTERMSIG(status) != SIGABRT) return 1;
    if (!exercise(gcc_pair, "canonical lin_pair") || !exercise(clang_pair, "Clang lin_pair")) return 1;
    std::puts("lin_pair: canonical and normalized Clang trampolines preserve register and stack arguments; unknown pad aborts");
}
