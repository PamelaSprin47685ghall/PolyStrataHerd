// herd/module.hpp — feature-module identity, selection, and load queries.
//
// Pure C++17. No llama, no ggml, no Dobby. The selector is a function of a
// graph and a spec string, so it can be tested without a linker section.
//
// A ModuleDesc lives in the "herd_modules" section as a one-element array,
// aligned to 8. A scalar would pick up 64-byte section alignment while the
// walker steps sizeof(ModuleDesc); the padding would be read as fields. The
// null-name anchor in the core translation unit keeps __start_herd_modules /
// __stop_herd_modules defined when no feature is linked.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace herd {

enum class ModuleStatus : std::uint8_t {
    Available = 0,
    Disabled,
    Active,
    Failed,
};

// Constant-initialized. Function pointers must be address constants (a free
// function, a static member, or nullptr). `requires` is a null-terminated list
// of module names, or nullptr when the module has no dependencies.
struct ModuleDesc {
    const char * name;
    const char * summary;
    const char * const * requires_;
    bool default_enabled;
    void (*preflight)();
    int (*register_seams)();
    void (*on_loaded)();
};

struct ModuleState {
    const char * name;
    const char * summary;
    ModuleStatus status;
    int seams_registered;
    int seams_installed;
    bool default_enabled;
};

// One node of the graph the selector sees. `requires_` has the same shape as
// ModuleDesc::requires_.
struct ModuleGraphNode {
    const char * name;
    const char * const * requires_;
    bool default_enabled;
};

struct SelectionResult {
    bool ok;
    std::string error;
    std::vector<std::string> ordered_modules;
};

// spec_or_null, evaluated left to right:
//   nullptr, "", "default"     modules with default_enabled, plus transitive deps
//   "all"                      every available module
//   "none", "off"              empty set
//   "phase,buffer"             exactly those, deps pulled in
//   "+prefab-split"            default set, then the named additions
//   "all,-reader"              base, then +name / -name refinements
//   "default,+prefab-split,-nkv"
// A later base word resets every earlier choice. "all,-reader,default" is the
// default set, and "all,none,+phase" is only phase (plus its dependencies).
// That is what makes HERD_MODULES="${HERD_MODULES},none,+phase" a real override
// instead of a refinement glued onto whatever the environment already said.
// Fail-closed: unknown name, explicit exclusion of a required dependency,
// a dependency that was not compiled in, or a cycle. An unmentioned dependency
// that is available and not explicitly excluded is pulled in.
[[nodiscard]] SelectionResult resolve_module_selection(
    const std::vector<ModuleGraphNode> & available, const char * spec_or_null);

// Runtime queries. Implemented by the loader (herd_patch.cpp), not the selector.
[[nodiscard]] std::vector<const ModuleDesc *> available_modules();
[[nodiscard]] std::vector<ModuleState> module_states();
[[nodiscard]] bool is_module_active(const char * name);
[[nodiscard]] std::string format_module_report();

// Load the modules named by spec (same grammar as the selector).
// One-shot bootstrap, matching install_all(): once module installation has
// finished, subsequent calls are idempotent no-ops returning the installed
// seam count. For programmatic selection, start with HERD_NO_AUTOLOAD=1 and
// invoke load_modules(...) once before running inference.
// Aborts, via the loader, if the spec is not ok — a half-loaded set is not a
// result this function returns. Returns the number of seams installed.
int load_modules(const char * spec);
int load_modules(const std::vector<std::string> & names);

} // namespace herd

#define HERD_MODULE_SECTION "herd_modules"

// `used` keeps the compiler from dropping the descriptor. It does not mark the
// ELF section SHF_GNU_RETAIN, so GNU ld --gc-sections can still discard every
// unreferenced herd_modules contribution and leave __start_ equal to __stop_.
// `retain` (GCC >= 11, Clang >= 13) is the flag that survives that pass. Older
// compilers expand this to nothing.
#ifndef HERD_ATTR_RETAIN
#  if defined(__has_attribute)
#    if __has_attribute(retain)
#      define HERD_ATTR_RETAIN , retain
#    else
#      define HERD_ATTR_RETAIN
#    endif
#  else
#    define HERD_ATTR_RETAIN
#  endif
#endif

// File scope only. `tag` is an identifier (use prefab_split, not prefab-split);
// the module's runtime name is name_lit and may contain hyphens.
#define HERD_MODULE(tag, name_lit, summary_lit, requires_ptr, default_en, preflight_fn, register_fn, loaded_fn) \
    extern "C" const ::herd::ModuleDesc herd_module_##tag[1]                                                   \
        __attribute__((used HERD_ATTR_RETAIN, aligned(8), section(HERD_MODULE_SECTION))) = {{                   \
            name_lit,                                                                                           \
            summary_lit,                                                                                        \
            requires_ptr,                                                                                       \
            default_en,                                                                                         \
            preflight_fn,                                                                                       \
            register_fn,                                                                                        \
            loaded_fn,                                                                                          \
        }};
