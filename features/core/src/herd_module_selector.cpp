// Pure selection. No llama, no ggml, no Dobby, no process state.
#include <herd/module.hpp>

#include <cctype>
#include <cstddef>
#include <functional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace herd {
namespace {

std::string trim_copy(const std::string & s) {
    std::size_t begin = 0;
    while (begin < s.size() &&
           std::isspace(static_cast<unsigned char>(s[begin])) != 0) {
        ++begin;
    }
    std::size_t end = s.size();
    while (end > begin &&
           std::isspace(static_cast<unsigned char>(s[end - 1])) != 0) {
        --end;
    }
    return s.substr(begin, end - begin);
}

std::vector<std::string> split_comma(const std::string & spec) {
    std::vector<std::string> tokens;
    std::string cur;
    for (std::size_t i = 0; i <= spec.size(); ++i) {
        if (i == spec.size() || spec[i] == ',') {
            std::string tok = trim_copy(cur);
            if (!tok.empty()) {
                tokens.push_back(std::move(tok));
            }
            cur.clear();
        } else {
            cur.push_back(spec[i]);
        }
    }
    return tokens;
}

std::string join_names(const std::vector<ModuleGraphNode> & available) {
    std::string out;
    for (std::size_t i = 0; i < available.size(); ++i) {
        if (i != 0) {
            out += ", ";
        }
        out += available[i].name != nullptr ? available[i].name : "(null)";
    }
    if (out.empty()) {
        out = "(none)";
    }
    return out;
}

SelectionResult fail(std::string error) {
    SelectionResult r;
    r.ok = false;
    r.error = std::move(error);
    return r;
}

enum class Base { None, Default, All };

bool is_base_word(const std::string & tok, Base * base) {
    if (tok == "all") {
        *base = Base::All;
        return true;
    }
    if (tok == "default") {
        *base = Base::Default;
        return true;
    }
    if (tok == "none" || tok == "off") {
        *base = Base::None;
        return true;
    }
    return false;
}

std::vector<std::string> require_names(const ModuleGraphNode & node, std::string * error) {
    std::vector<std::string> names;
    if (node.requires_ == nullptr) {
        return names;
    }
    for (const char * const * p = node.requires_; *p != nullptr; ++p) {
        if ((*p)[0] == '\0') {
            *error = std::string("module '") + node.name + "' has an empty dependency name";
            return {};
        }
        names.emplace_back(*p);
    }
    return names;
}

} // namespace

SelectionResult resolve_module_selection(const std::vector<ModuleGraphNode> & available,
                                        const char * spec_or_null) {
    std::unordered_map<std::string, std::size_t> index;
    index.reserve(available.size());
    for (std::size_t i = 0; i < available.size(); ++i) {
        if (available[i].name == nullptr) {
            return fail("available module has a null name");
        }
        if (available[i].name[0] == '\0') {
            return fail("available module has an empty name");
        }
        const std::string name(available[i].name);
        if (!index.emplace(name, i).second) {
            return fail("duplicate module name: " + name);
        }
    }

    const std::string spec = spec_or_null == nullptr ? std::string() : trim_copy(spec_or_null);
    const std::vector<std::string> tokens = split_comma(spec);

    Base base = Base::Default;
    std::size_t start = 0;
    if (!tokens.empty()) {
        if (is_base_word(tokens[0], &base)) {
            start = 1;
        } else if (tokens[0][0] == '+' || tokens[0][0] == '-') {
            base = Base::Default;
            start = 0;
        } else {
            base = Base::None;
            start = 0;
        }
    }

    const std::size_t n = available.size();
    std::vector<char> selected(n, 0);
    std::vector<char> excluded(n, 0);

    auto apply_base = [&](Base b) {
        selected.assign(n, 0);
        excluded.assign(n, 0);
        if (b == Base::All) {
            selected.assign(n, 1);
        } else if (b == Base::Default) {
            for (std::size_t i = 0; i < n; ++i) {
                selected[i] = available[i].default_enabled ? 1 : 0;
            }
        }
    };
    apply_base(base);

    auto lookup = [&](const std::string & name, std::size_t * out) -> bool {
        const auto it = index.find(name);
        if (it == index.end()) {
            return false;
        }
        *out = it->second;
        return true;
    };

    for (std::size_t t = start; t < tokens.size(); ++t) {
        const std::string & tok = tokens[t];
        Base reset = Base::None;
        if (is_base_word(tok, &reset)) {
            apply_base(reset);
            continue;
        }
        if (tok == "+" || tok == "-") {
            return fail("malformed module spec token '" + tok + "'");
        }
        const bool remove = tok[0] == '-';
        const bool add = tok[0] == '+';
        const std::string name = (add || remove) ? tok.substr(1) : tok;
        if (name.empty()) {
            return fail("malformed module spec token '" + tok + "'");
        }
        std::size_t idx = 0;
        if (!lookup(name, &idx)) {
            return fail("unknown module '" + name + "'; available: " + join_names(available));
        }
        if (remove) {
            selected[idx] = 0;
            excluded[idx] = 1;
        } else {
            selected[idx] = 1;
            excluded[idx] = 0;
        }
    }

    std::vector<std::size_t> work;
    work.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (selected[i] != 0) {
            work.push_back(i);
        }
    }

    for (std::size_t k = 0; k < work.size(); ++k) {
        const std::size_t i = work[k];
        std::string req_error;
        const std::vector<std::string> deps = require_names(available[i], &req_error);
        if (!req_error.empty()) {
            return fail(std::move(req_error));
        }
        for (const std::string & dep : deps) {
            std::size_t d = 0;
            if (!lookup(dep, &d)) {
                return fail("module '" + std::string(available[i].name) + "' requires '" + dep +
                            "', which is not compiled in; available: " + join_names(available));
            }
            if (excluded[d] != 0) {
                return fail("module '" + std::string(available[i].name) + "' requires '" + dep +
                            "', which was explicitly excluded");
            }
            if (selected[d] == 0) {
                selected[d] = 1;
                work.push_back(d);
            }
        }
    }

    std::vector<std::vector<std::size_t>> dep_edges(n);
    std::unordered_set<std::uint64_t> seen_edge;
    auto edge_key = [](std::size_t from, std::size_t to) -> std::uint64_t {
        return (static_cast<std::uint64_t>(from) << 32) | static_cast<std::uint64_t>(to);
    };
    for (std::size_t i = 0; i < n; ++i) {
        if (selected[i] == 0) {
            continue;
        }
        std::string req_error;
        const std::vector<std::string> deps = require_names(available[i], &req_error);
        if (!req_error.empty()) {
            return fail(std::move(req_error));
        }
        for (const std::string & dep : deps) {
            const std::size_t d = index.find(dep)->second;
            if (seen_edge.insert(edge_key(i, d)).second) {
                dep_edges[i].push_back(d);
            }
        }
    }

    std::vector<int> color(n, 0);
    std::vector<std::size_t> path;
    std::string cycle;
    std::function<bool(std::size_t)> dfs = [&](std::size_t u) -> bool {
        color[u] = 1;
        path.push_back(u);
        for (std::size_t d : dep_edges[u]) {
            if (selected[d] == 0) {
                continue;
            }
            if (color[d] == 1) {
                cycle.clear();
                bool emit = false;
                for (std::size_t node : path) {
                    if (node == d) {
                        emit = true;
                    }
                    if (!emit) {
                        continue;
                    }
                    if (!cycle.empty()) {
                        cycle += " -> ";
                    }
                    cycle += available[node].name;
                }
                cycle += " -> ";
                cycle += available[d].name;
                return true;
            }
            if (color[d] == 0 && dfs(d)) {
                return true;
            }
        }
        path.pop_back();
        color[u] = 2;
        return false;
    };
    for (std::size_t i = 0; i < n; ++i) {
        if (selected[i] != 0 && color[i] == 0 && dfs(i)) {
            return fail("dependency cycle: " + cycle);
        }
    }

    std::vector<std::vector<std::size_t>> dependents(n);
    std::vector<int> indeg(n, 0);
    std::size_t selected_count = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (selected[i] == 0) {
            continue;
        }
        ++selected_count;
        for (std::size_t d : dep_edges[i]) {
            dependents[d].push_back(i);
            ++indeg[i];
        }
    }

    std::set<std::size_t> ready;
    for (std::size_t i = 0; i < n; ++i) {
        if (selected[i] != 0 && indeg[i] == 0) {
            ready.insert(i);
        }
    }

    SelectionResult result;
    result.ok = true;
    result.ordered_modules.reserve(selected_count);
    while (!ready.empty()) {
        const std::size_t i = *ready.begin();
        ready.erase(ready.begin());
        result.ordered_modules.emplace_back(available[i].name);
        for (std::size_t v : dependents[i]) {
            if (--indeg[v] == 0) {
                ready.insert(v);
            }
        }
    }
    if (result.ordered_modules.size() != selected_count) {
        return fail("dependency cycle: unresolved after selection");
    }
    return result;
}

} // namespace herd
