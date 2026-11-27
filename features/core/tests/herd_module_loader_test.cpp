// The module selector, as a pure function of a graph and a spec string.
// No linker section, no Dobby, no llama: every failure here is a selection bug.
#include <herd/module.hpp>

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char * what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

void check_error_has(const herd::SelectionResult & result, const char * needle, const char * what) {
    check(!result.ok, what);
    if (result.error.find(needle) == std::string::npos) {
        std::fprintf(stderr, "FAIL: %s (error was: %s)\n", what, result.error.c_str());
        ++failures;
    }
}

bool contains_in_order(const std::vector<std::string> & names,
                       std::initializer_list<const char *> expected) {
    std::size_t at = 0;
    for (const char * want : expected) {
        bool found = false;
        for (; at < names.size(); ++at) {
            if (names[at] == want) {
                found = true;
                ++at;
                break;
            }
        }
        if (!found) {
            return false;
        }
    }
    return true;
}

bool has(const std::vector<std::string> & names, const char * want) {
    for (const std::string & name : names) {
        if (name == want) {
            return true;
        }
    }
    return false;
}

const char * phase_requires[]  = {nullptr};
const char * buffer_requires[] = {"phase", nullptr};
const char * nkv_requires[]    = {nullptr};
// Synthetic selector fixture, not the product DAG. Two modules name the same
// dependency so a pull, a fan-out, and an order assertion share one graph.
// The product feature `reader` does not require `phase`; that edge is checked
// by tools/verify_modules.py against CMake DEPENDS, not by this sample.
const char * reader_requires[] = {"phase", nullptr};
const char * split_requires[]  = {nullptr};
const char * a_requires[]      = {"b", nullptr};
const char * b_requires[]      = {"a", nullptr};
const char * cycle3_a[]        = {"b", nullptr};
const char * cycle3_b[]        = {"c", nullptr};
const char * cycle3_c[]        = {"a", nullptr};
const char * left_requires[]   = {"root", nullptr};
const char * right_requires[]  = {"root", nullptr};
const char * join_requires[]   = {"left", "right", nullptr};

herd::ModuleGraphNode node(const char * name, const char * const * reqs, bool enabled) {
    return herd::ModuleGraphNode{name, reqs, enabled};
}

std::vector<herd::ModuleGraphNode> sample() {
    return {
        node("phase", phase_requires, true),
        node("buffer", buffer_requires, true),
        node("nkv", nkv_requires, true),
        node("reader", reader_requires, false),
        node("prefab-split", split_requires, false),
    };
}

} // namespace

int main() {
    {
        const auto result = herd::resolve_module_selection(sample(), nullptr);
        check(result.ok, "null spec is a valid default selection");
        check(has(result.ordered_modules, "phase"), "default keeps phase");
        check(has(result.ordered_modules, "buffer"), "default keeps buffer");
        check(has(result.ordered_modules, "nkv"), "default keeps nkv");
        check(!has(result.ordered_modules, "reader"), "default skips reader");
        check(!has(result.ordered_modules, "prefab-split"), "default skips prefab-split");
        check(contains_in_order(result.ordered_modules, {"phase", "buffer"}),
              "default orders phase before buffer");
    }
    {
        const auto empty = herd::resolve_module_selection(sample(), "");
        const auto named = herd::resolve_module_selection(sample(), "default");
        check(empty.ok && named.ok, "empty and 'default' are accepted");
        check(empty.ordered_modules == named.ordered_modules,
              "empty spec and 'default' select the same set");
    }
    {
        const auto result = herd::resolve_module_selection(sample(), "all");
        check(result.ok, "'all' is accepted");
        check(result.ordered_modules.size() == 5, "'all' selects every available module");
        check(has(result.ordered_modules, "reader"), "'all' includes default_enabled=false");
        check(has(result.ordered_modules, "prefab-split"), "'all' includes prefab-split");
        check(contains_in_order(result.ordered_modules, {"phase", "reader"}),
              "'all' still orders a dependency before its dependent");
    }
    {
        const auto none = herd::resolve_module_selection(sample(), "none");
        const auto off  = herd::resolve_module_selection(sample(), "off");
        check(none.ok && none.ordered_modules.empty(), "'none' selects nothing");
        check(off.ok && off.ordered_modules.empty(), "'off' selects nothing");
    }
    {
        const auto result = herd::resolve_module_selection(sample(), "buffer");
        check(result.ok, "explicit 'buffer' is accepted");
        check(has(result.ordered_modules, "buffer"), "explicit set keeps buffer");
        check(has(result.ordered_modules, "phase"), "explicit 'buffer' pulls phase");
        check(!has(result.ordered_modules, "nkv"), "explicit 'buffer' does not pull nkv");
        check(contains_in_order(result.ordered_modules, {"phase", "buffer"}),
              "pulled dependency precedes the module that named it");
    }
    {
        const auto result = herd::resolve_module_selection(sample(), " +prefab-split, -reader ");
        check(result.ok, "delta spec with whitespace is accepted");
        check(has(result.ordered_modules, "phase"), "delta mode starts from the default set");
        check(has(result.ordered_modules, "prefab-split"), "delta mode adds +prefab-split");
        check(!has(result.ordered_modules, "reader"), "delta mode can name a module that was already out");
    }
    {
        const auto result = herd::resolve_module_selection(sample(), "all,-reader");
        check(result.ok, "'all,-reader' is accepted");
        check(!has(result.ordered_modules, "reader"), "'all,-reader' drops reader");
        check(has(result.ordered_modules, "prefab-split"), "'all,-reader' keeps prefab-split");
        check(has(result.ordered_modules, "buffer"), "'all,-reader' keeps buffer");
    }
    {
        // A later base word wipes the choices to its left. Shell users append
        // ",none,+phase" to an inherited HERD_MODULES and expect an override.
        const auto back_to_default =
            herd::resolve_module_selection(sample(), "all,-reader,default");
        const auto named_default = herd::resolve_module_selection(sample(), "default");
        check(back_to_default.ok, "'all,-reader,default' is accepted");
        check(back_to_default.ordered_modules == named_default.ordered_modules,
              "a later 'default' resets the selection that preceded it");

        const auto only_phase = herd::resolve_module_selection(sample(), "all,none,+phase");
        check(only_phase.ok, "'all,none,+phase' is accepted");
        check(only_phase.ordered_modules.size() == 1, "'none' cleared the 'all' base");
        check(has(only_phase.ordered_modules, "phase"), "'+phase' survived the reset");
        check(!has(only_phase.ordered_modules, "buffer"),
              "a dependency is not pulled by a base that a later word erased");
    }
    {
        const auto result = herd::resolve_module_selection(sample(), "buffer,-phase");
        check_error_has(result, "explicitly excluded",
                        "excluding a required dependency fails closed");
    }
    {
        const auto result = herd::resolve_module_selection(sample(), "no-such-module");
        check_error_has(result, "unknown module", "an unknown name fails closed");
        check(result.error.find("phase") != std::string::npos,
              "an unknown-name error lists an available module");
    }
    {
        std::vector<herd::ModuleGraphNode> missing = {
            node("buffer", buffer_requires, true),
        };
        const auto result = herd::resolve_module_selection(missing, "buffer");
        check_error_has(result, "not compiled in",
                        "a dependency absent from the image fails closed");
    }
    {
        std::vector<herd::ModuleGraphNode> cycle = {
            node("a", a_requires, true),
            node("b", b_requires, true),
        };
        const auto result = herd::resolve_module_selection(cycle, "all");
        check_error_has(result, "cycle", "a two-node cycle fails closed");
    }
    {
        std::vector<herd::ModuleGraphNode> cycle = {
            node("a", cycle3_a, true),
            node("b", cycle3_b, true),
            node("c", cycle3_c, true),
        };
        // a requires b, b requires c, c requires a.
        const auto result = herd::resolve_module_selection(cycle, "a");
        check_error_has(result, "cycle", "a three-node cycle fails closed");
    }
    {
        std::vector<herd::ModuleGraphNode> duplicated = {
            node("phase", phase_requires, true),
            node("phase", phase_requires, false),
        };
        const auto result = herd::resolve_module_selection(duplicated, "all");
        check_error_has(result, "duplicate module name",
                        "a duplicated available name fails closed");
    }
    {
        const auto result = herd::resolve_module_selection(sample(), " phase, phase ,buffer ");
        check(result.ok, "whitespace and a repeated token are accepted");
        check(has(result.ordered_modules, "phase"), "trimmed token 'phase' is kept");
        check(has(result.ordered_modules, "buffer"), "trimmed token 'buffer' is kept");
        int phase_count = 0;
        for (const std::string & name : result.ordered_modules) {
            if (name == "phase") {
                ++phase_count;
            }
        }
        check(phase_count == 1, "a repeated spec token does not duplicate the module");
    }
    {
        const char * root_none[] = {nullptr};
        std::vector<herd::ModuleGraphNode> diamond = {
            node("join", join_requires, true),
            node("right", right_requires, true),
            node("left", left_requires, true),
            node("root", root_none, true),
        };
        const auto result = herd::resolve_module_selection(diamond, "join");
        check(result.ok, "a diamond selection is accepted");
        check(contains_in_order(result.ordered_modules, {"root", "left"}),
              "root precedes left");
        check(contains_in_order(result.ordered_modules, {"root", "right"}),
              "root precedes right");
        check(contains_in_order(result.ordered_modules, {"left", "join"}),
              "left precedes join");
        check(contains_in_order(result.ordered_modules, {"right", "join"}),
              "right precedes join");
        // Ties among ready nodes follow available order, not alphabetical order.
        // The fixture lists right before left, and "left" < "right" alphabetically,
        // so an alphabetical sort would emit left first. Emitting right first
        // proves the tie-break is the available-list index.
        check(contains_in_order(result.ordered_modules, {"right", "left"}),
              "ready nodes keep available order, not alphabetical order");
    }

    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::fprintf(stderr, "module loader: selection, order, and fail-closed specs\n");
    return 0;
}
