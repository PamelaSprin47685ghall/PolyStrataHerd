// Keep the host pages of resident experts.
//
// Engine::trim() advises MADV_DONTNEED on the experts it just answered with, and the
// page-table invalidation that follows holds the next answer's first prefill on a GPU
// fence for 1.5-1.9 s when requests arrive back to back.  Two seams: trim() marks its
// own call and reads this engine's state (fully resident, not pooled) and the machine's
// headroom; drop_pages() then skips only the drops made inside that call, on this
// thread, for a whole expert tile. An unpooled, static, partially resident engine may also
// release complete GPU-only pages after upstream trim. Other configurations
// and callers keep upstream behaviour.

#include <herd/module.hpp>
#include <herd/patch.hpp>

#include <engine.hpp>

#include <resident_trim/policy.hpp>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <dlfcn.h>
#include <elf.h>
#include <fcntl.h>
#include <link.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <herd/env.hpp>

namespace {

using herd::resident_trim::keep_drop;
using herd::resident_trim::kPlentifulKb;
using herd::resident_trim::Scope;
using herd::resident_trim::should_keep;

using Engine = strata::poly::Engine;

// One /proc/meminfo read per answer: paid once per trim, not once per expert.
bool memory_is_plentiful() {
    const int fd = ::open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    char buf[4096];
    const ssize_t got = ::read(fd, buf, sizeof buf - 1);
    ::close(fd);
    if (got <= 0) return false;
    buf[got] = '\0';
    const char* p = std::strstr(buf, "MemAvailable:");
    const std::uint64_t kb = p ? std::strtoull(p + 13, nullptr, 10) : 0;
    return kb >= (std::uint64_t) kPlentifulKb;
}

// What one memory controller file says.  "max" is a real answer (no limit); a file that
// cannot be read or parsed is not, and the module then keeps upstream behaviour rather
// than assume there is room.
enum class Limit { kNoFile, kUnlimited, kValue, kUnreadable };

Limit read_limit(const char* file, unsigned long long& out) {
    FILE* f = std::fopen(file, "r");
    if (!f) return errno == ENOENT ? Limit::kNoFile : Limit::kUnreadable;
    char buf[64] = {0};
    const bool got = std::fgets(buf, sizeof buf, f) != nullptr;
    std::fclose(f);
    if (!got) return Limit::kUnreadable;
    if (std::strncmp(buf, "max", 3) == 0) return Limit::kUnlimited;
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(buf, &end, 10);
    if (end == buf || errno != 0) return Limit::kUnreadable;
    out = v;
    return Limit::kValue;
}

// The host can have memory to spare while this service is capped by its own cgroup.
// Keep the upstream drops unless the remaining room inside that cgroup is as large as
// the floor the host check uses.  A cgroup without a memory controller, or with a
// literal "max", leaves the decision to the host check; a limit that cannot be read is
// never treated as room.
bool cgroup_has_room() {
    char path[1024] = {0};
    if (FILE* f = std::fopen("/proc/self/cgroup", "r")) {
        char line[1024];
        while (std::fgets(line, sizeof line, f) != nullptr) {
            if (std::strncmp(line, "0::", 3) != 0) continue;
            std::size_t n = std::strlen(line + 3);
            while (n > 0 && line[3 + n - 1] == '\n') --n;
            if (n < sizeof path) {
                std::memcpy(path, line + 3, n);
                path[n] = '\0';
            }
            break;
        }
        std::fclose(f);
    }
    if (path[0] == '\0') return true;   // no cgroup v2 here: the host check is the boundary

    char file[2048];
    char dir[1024];
    std::snprintf(dir, sizeof dir, "%s", path);
    unsigned long long tightest = 0;
    bool any = false;
    for (;;) {   // every level counts: a cgroup's own cap and each ancestor's apply together
        std::snprintf(file, sizeof file, "/sys/fs/cgroup%s/memory.max", dir);
        unsigned long long limit = 0;
        const Limit how = read_limit(file, limit);
        if (how == Limit::kUnreadable) return false;   // never treat an unknown cap as room
        if (how == Limit::kValue) {
            std::snprintf(file, sizeof file, "/sys/fs/cgroup%s/memory.current", dir);
            unsigned long long used = 0;
            if (read_limit(file, used) != Limit::kValue) return false;
            if (used >= limit) return false;
            const unsigned long long room = limit - used;
            if (!any || room < tightest) {
                tightest = room;
                any = true;
            }
        }
        if (std::strcmp(dir, "/") == 0) break;
        char* slash = std::strrchr(dir, '/');
        if (slash == nullptr) break;
        if (slash == dir) {
            dir[0] = '/';
            dir[1] = '\0';
        } else {
            *slash = '\0';
        }
    }
    return !any || tightest >= (unsigned long long) kPlentifulKb * 1024ull;
}

void* g_trim = nullptr;
void* g_drop = nullptr;

void resident_drop(const std::uint8_t* p, std::size_t n) {
    // The scope decided once per trim() whether this engine's drops may stay, so a drop
    // is kept only inside that call, on this thread, for a whole expert tile.
    if (keep_drop(n)) return;
    reinterpret_cast<void (*)(const std::uint8_t*, std::size_t)>(g_drop)(p, n);
}

void resident_trim(void* self) {
    auto* e = static_cast<Engine*>(self);
    const bool plentiful = memory_is_plentiful() && cgroup_has_room();
    const bool unpooled = herd::resident_trim::effective_unpooled(e->pool_ != nullptr, e->opt_.ram_experts_mib);
    const auto mode = herd::resident_trim::decide_trim(
        e->cached_experts(), e->total_experts(), unpooled, plentiful,
        e->n_swap_ > 0, !e->mirror_of_.empty(), e->split_);
    {
        Scope scope(mode == herd::resident_trim::TrimMode::kKeep);
        reinterpret_cast<void (*)(void*)>(g_trim)(self);
    }
    const char* trace = herd::env_str("HERD_RESIDENT_TRIM_TRACE");
    const bool report = trace && std::strcmp(trace, "1") == 0;
    if (mode != herd::resident_trim::TrimMode::kPartial) {
        if (report) std::fprintf(stderr, "[herd-resident-trim] %s resident=%d/%d\n",
                                 mode == herd::resident_trim::TrimMode::kKeep ? "keep" : "native",
                                 e->cached_experts(), e->total_experts());
        return;
    }

    const auto page = ::sysconf(_SC_PAGESIZE);
    if (page <= 0) return;
    using herd::resident_trim::Span;
    std::vector<Span> hot, cold;
    for (const auto& layer : e->layers_) {
        if (!layer.moe) continue;
        for (int i = 0; i < e->n_expert_; ++i) {
            auto& spans = layer.slot[std::size_t(i)] ? hot : cold;
            const auto add = [&](const std::uint8_t* p, std::size_t n) {
                const auto a = reinterpret_cast<std::uintptr_t>(p);
                if (p && n && n <= UINTPTR_MAX - a) spans.push_back({a, a + n});
            };
            // A fused file tensor owns the adjoining gate and up bytes as
            // one span; split tensors keep independent mappings and strides.
            add(layer.exp_gate + std::size_t(i) * layer.gu_stride, layer.gu_stride);
            if (layer.gu_stride == layer.gu_bytes)
                add(layer.exp_up + std::size_t(i) * layer.u_stride, layer.u_stride);
            add(layer.exp_down + std::size_t(i) * layer.d_bytes, layer.d_bytes);
        }
    }
    const auto pages = herd::resident_trim::resident_pages(hot, cold, std::size_t(page));
    std::size_t advised = 0;
    for (const auto& span : pages)
        if (::madvise(reinterpret_cast<void*>(span.begin), span.end - span.begin, MADV_DONTNEED) == 0)
            advised += span.end - span.begin;
    if (report) std::fprintf(stderr, "[herd-resident-trim] partial resident=%d/%d advised_bytes=%zu spans=%zu\n",
                     e->cached_experts(), e->total_experts(), advised, pages.size());
}

// drop_pages lives in an anonymous namespace, so it has no dynamic symbol and
// DobbySymbolResolver cannot see it.  Read our own .symtab and add the load bias of
// the main executable to the symbol value instead.
std::uintptr_t main_bias() {
    struct Find {
        static int cb(struct dl_phdr_info* info, std::size_t, void* out) {
            if (info->dlpi_name == nullptr || info->dlpi_name[0] == '\0') {
                *static_cast<std::uintptr_t*>(out) = (std::uintptr_t) info->dlpi_addr;
                return 1;
            }
            return 0;
        }
    };
    std::uintptr_t bias = 0;
    dl_iterate_phdr(&Find::cb, &bias);
    return bias;
}

void* symbol_from_symtab(const char* want) {
    const int fd = ::open("/proc/self/exe", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return nullptr;
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        return nullptr;
    }
    void* map = ::mmap(nullptr, (std::size_t) st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (map == MAP_FAILED) return nullptr;
    const auto* base = static_cast<const std::uint8_t*>(map);
    const auto* eh = reinterpret_cast<const Elf64_Ehdr*>(base);
    void* found = nullptr;
    std::size_t matches = 0;
    if (eh->e_ident[EI_CLASS] == ELFCLASS64 && eh->e_shoff > 0 && eh->e_shnum > 0) {
        const auto* sh = reinterpret_cast<const Elf64_Shdr*>(base + eh->e_shoff);
        for (int i = 0; i < eh->e_shnum; ++i) {
            if (sh[i].sh_type != SHT_SYMTAB || sh[i].sh_offset == 0) continue;
            const auto* syms = reinterpret_cast<const Elf64_Sym*>(base + sh[i].sh_offset);
            const char* str = reinterpret_cast<const char*>(base + sh[sh[i].sh_link].sh_offset);
            const std::size_t count = sh[i].sh_size / sizeof(Elf64_Sym);
            for (std::size_t k = 0; k < count; ++k) {
                if (syms[k].st_name == 0 || syms[k].st_value == 0) continue;
                const int kind = ELF64_ST_TYPE(syms[k].st_info);
                if (kind != STT_FUNC && kind != STT_GNU_IFUNC) continue;
                if (std::strcmp(str + syms[k].st_name, want) != 0) continue;
                // An anonymous-namespace name may exist once per translation unit.  Two
                // matches mean the address is ambiguous, so the module refuses rather
                // than pick the first and patch the wrong function.
                if (++matches == 1) {
                    found = (void*) (main_bias() + (std::uintptr_t) syms[k].st_value);
                } else {
                    ::munmap(map, (std::size_t) st.st_size);
                    return nullptr;
                }
            }
        }
    }
    ::munmap(map, (std::size_t) st.st_size);
    return found;
}

void* resolve_local(const char* name) {
    void* p = herd::resolve(name);
    return p ? p : symbol_from_symtab(name);
}

int register_seams() {
    static const char* kTrim = "_ZN6strata4poly6Engine4trimEv";
    static const char* kDrop = "_ZN6strata4poly12_GLOBAL__N_1L10drop_pagesEPKhm";
    void* trim = resolve_local(kTrim);
    void* drop = resolve_local(kDrop);
    if (!trim || !drop) {
        std::fprintf(stderr, "[herd] resident-trim: FATAL: trim=%p drop_pages=%p (strata-poly required)\n",
                     trim, drop);
        std::abort();
    }
    (void) herd::add_for("resident-trim", "resident-trim.trim", trim, herd::raw(&resident_trim), &g_trim,
                         nullptr);
    (void) herd::add_for("resident-trim", "resident-trim.drop_pages", drop, herd::raw(&resident_drop),
                         &g_drop, nullptr);
    std::fprintf(stderr, "[herd] resident-trim: 2 seams live (resident experts keep their host pages)\n");
    return 2;
}

}  // namespace

HERD_MODULE(resident_trim, "resident-trim",
            "Keep resident experts' host pages instead of dropping them after each answer",
            nullptr, false, nullptr, register_seams, nullptr)
