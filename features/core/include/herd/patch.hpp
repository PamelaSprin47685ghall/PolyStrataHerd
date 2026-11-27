// herd/patch.hpp — seam declaration surface.
//
// A seam is one function-level patch: an upstream address, a replacement with
// the same ABI, and a slot where Dobby writes the trampoline to the original.
//
// Seams live in a linker section, not in registering globals. Each HERD_SEAM
// emits a constant-initialized SeamDesc into `herd_seams`, so the table is valid
// the instant the image is loaded. The loader installs from a constructor at
// priority 102, after every feature's preflight and after register_seams() has
// run inside that same constructor. A registering global would itself be a
// priority-65535 initializer, which runs *after* the constructor that needs its
// entry; that is why an overlay cannot rely on static-init registration to patch
// a binary whose main() it does not own.
//
// Constant initialization also matters for what a descriptor may contain: only
// address constants (a function pointer, the address of a global, a string
// literal). A member function pointer does not qualify in the Itanium ABI, so
// add() / add_for() remain for those, called from a module's register_seams().
#pragma once

#include <herd/module.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace herd {

struct Seam {
    const char * name;   // diagnostic identity, also the lookup key
    void *       target; // upstream entry point being replaced
    void *       replace;// our function, identical ABI
    void **      origin; // Dobby writes the callable original here
    int *        hits;   // incremented by the replacement, for tests
    // Atomic, because the writer and the readers are on different sides of a lock.
    // install_all() stores true under the registry mutex; the readers -- the exit
    // reports and tests polling seam state -- take no lock, and a plain bool read
    // there is a data race on a byte that decides whether a binary reports itself
    // as patched. The type is also why Seam cannot be copy-assigned once published:
    // add() fills the fields one at a time for that reason.
    std::atomic<bool> installed;
    // Owning feature, or nullptr for a standalone seam (tests, HERD_SEAM).
    // Appended: the six fields above stay in the order existing readers use.
    const char * module;
};

// One entry of the `herd_seams` section. Deliberately a separate type from Seam:
// this one must be constant-initializable, so it carries no bool and no computed
// state, only addresses. The runtime copies each descriptor into its Seam table
// at install time. `module` is appended so every existing five-field reader of
// the prefix still matches, and the entry stays 6 pointers (48 bytes, align 8).
struct SeamDesc {
    const char * name;
    void *       target;
    void *       replace;
    void **      origin;
    int *        hits;
    const char * module;
};

// Append a seam to the static table. Every rejected input is a programming
// error and aborts here: a seam that silently fails to register would leave the
// program running upstream code while claiming to be patched.
// Tags the seam with the module currently inside register_seams(), or nullptr
// when called from a test or from outside any module.
[[nodiscard]] Seam * add(const char * name, void * target, void * replace, void ** origin, int * hits);

// Same as add(), but the owner is explicit. nullptr module is a standalone seam.
// A non-null module name does not have to name a compiled ModuleDesc at
// registration time: tests tag seams this way. install_all() is the gate. A
// static HERD_MODULE_SEAM whose module string matches no descriptor is a link
// error and aborts there; a dynamic add_for() owner that was never discovered
// is treated as standalone and still installs.
[[nodiscard]] Seam * add_for(const char * module, const char * name, void * target, void * replace,
                             void ** origin, int * hits);

// Install seams for the selected feature set. Reads HERD_MODULES (default
// "default") unless load_modules() was used. Call once, before any upstream
// function that might be hooked. Aborts on failure: a seam that does not
// install means the upstream symbol moved, and continuing would run an
// unpatched engine while claiming to be patched. Idempotent: a second call is a
// no-op that returns the same count, because re-hooking an already patched entry
// would point the trampoline at our own replacement. Re-entering from inside a
// replacement returns the live count, not zero.
int install_all();

const Seam * find(const char * name);
int          hits(const char * name);

// How many seams are registered to this module, and how many of those Dobby
// actually installed. nullptr counts standalone seams.
int seam_count_for(const char * module);
int seams_installed_for(const char * module);

// Resolve an upstream symbol by name. Needed for file-local functions (static,
// anonymous namespace) and for anything without a header declaration. Returns
// null when the running image has no such symbol.
void * resolve(const char * symbol);
void * resolve_in(const char * image, const char * symbol);

// Convert "any callable" to the void* Dobby wants. Works for free functions,
// static members and non-virtual member functions. Virtual members are a vtable
// offset, not an address: resolve those by mangled name instead.
template <typename T>
inline void * raw(T fn) {
    static_assert(std::is_pointer_v<T> || std::is_member_function_pointer_v<T>,
                  "herd::raw needs a function pointer");
    if constexpr (std::is_member_function_pointer_v<T>) {
        static_assert(sizeof(T) == sizeof(void *), "member function pointer must fit a void*");
        union { T fn; void * ptr; } u{fn};
        // An Itanium-ABI pointer to a *virtual* member function is a vtable
        // offset (odd, or far below any mapped text), not a code address.
        // Handing that to DobbyHook writes over the vtable, which fails much
        // later and somewhere else; refuse it at the source.
        const auto address = reinterpret_cast<std::uintptr_t>(u.ptr);
        if (address != 0 && ((address & 1u) != 0 || address < 0x1000u)) {
            std::fprintf(stderr,
                         "[herd] FATAL: herd::raw got a virtual member function "
                         "(vtable offset %p); resolve it by mangled name instead\n",
                         u.ptr);
            std::abort();
        }
        return u.ptr;
    } else {
        return reinterpret_cast<void *>(fn);
    }
}

} // namespace herd

#define HERD_CAT_I(a, b) a##b
#define HERD_CAT(a, b) HERD_CAT_I(a, b)

#define HERD_SEAM_SECTION "herd_seams"

// See HERD_ATTR_RETAIN in module.hpp. Redefined here so a translation unit that
// includes only this header still expands the seam macros, and so a later
// include of module.hpp does not see a second definition.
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

// HERD_SEAM(tag, "name", &upstream_fn, &our_fn, &orig_slot, &hit_counter)
// The tag only names the generated variable; it must be unique per translation
// unit. `origin` is the address of the variable Dobby should fill in.
// Standalone: module is nullptr. Prefer HERD_MODULE_SEAM inside a feature.
#define HERD_SEAM(tag, name_text, target, replace, origin, hits_ptr)                       \
    extern "C" {                                                                           \
    /* No namespace, no constructor: this is an initialized-at-link-time constant.        \
       The two casts are the only expressions, and both are address constants, so no      \
       dynamic initializer is emitted and nothing has to run before it can be read. */    \
    /* An array of one, explicitly aligned to pointer size. Without the array,    \
       each object got 64-byte section alignment on this toolchain, so the        \
       entries were 64 bytes apart while the walker stepped by sizeof(SeamDesc).  \
       An array makes the section's alignment the element's, and the stride       \
       sizeof(SeamDesc) again. Do not "simplify" this back to a scalar. */        \
    __attribute__((used HERD_ATTR_RETAIN, aligned(8), section(HERD_SEAM_SECTION)))  \
    const ::herd::SeamDesc HERD_CAT(herd_seam_, tag)[1] = {{                        \
        name_text,                                                                  \
        reinterpret_cast<void *>(target),                                           \
        reinterpret_cast<void *>(replace),                                          \
        reinterpret_cast<void **>(origin),                                          \
        hits_ptr,                                                                   \
        nullptr,                                                                    \
    }};                                                                             \
    }

// HERD_MODULE_SEAM(tag, "feature", "name", &upstream_fn, &our_fn, &orig_slot, &hits)
// Same section, same [1]+aligned(8) fence, with the owning feature named.
// module_name must be a string literal (an address constant).
#define HERD_MODULE_SEAM(tag, module_name, name_text, target, replace, origin, hits_ptr)   \
    extern "C" {                                                                           \
    __attribute__((used HERD_ATTR_RETAIN, aligned(8), section(HERD_SEAM_SECTION)))         \
    const ::herd::SeamDesc HERD_CAT(herd_seam_, tag)[1] = {{                               \
        name_text,                                                                         \
        reinterpret_cast<void *>(target),                                                  \
        reinterpret_cast<void *>(replace),                                                 \
        reinterpret_cast<void **>(origin),                                                 \
        hits_ptr,                                                                          \
        module_name,                                                                       \
    }};                                                                                    \
    }

// Member functions cannot go through HERD_SEAM / HERD_MODULE_SEAM: converting a
// member pointer to void* is not an address constant in the Itanium ABI, so the
// descriptor would need a dynamic initializer and the ordering guarantee above
// would be lost. Use herd::add_for() from register_seams() instead.
