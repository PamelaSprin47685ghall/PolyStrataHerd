#pragma once

#include <cstddef>

namespace herd::research {
// Pre-install check for the PRIVATE integration plan only. The caller must
// resolve all selected addresses before use, keep selection immutable, and
// never enter the underlying installer on a non-ok result.
struct CandidateSeam {
    const char* name;
    const void* resolved;
    bool selected;
};
enum class Check { ok, unresolved, duplicate_target };
struct SeamProblem {
    Check status;
    const char* first = nullptr;
    const char* second = nullptr;
};

inline SeamProblem preflight(const CandidateSeam* seams, std::size_t count) noexcept {
    for (std::size_t i = 0; i < count; ++i) {
        if (!seams[i].selected) continue;
        if (!seams[i].resolved) return {Check::unresolved, seams[i].name};
        for (std::size_t j = 0; j < i; ++j) {
            if (seams[j].selected && seams[j].resolved == seams[i].resolved)
                return {Check::duplicate_target, seams[j].name, seams[i].name};
        }
    }
    return {Check::ok};
}

template <class Install>
SeamProblem apply(const CandidateSeam* seams, std::size_t count, Install install) {
    const auto problem = preflight(seams, count);
    if (problem.status != Check::ok) return problem;
    for (std::size_t i = 0; i < count; ++i)
        if (seams[i].selected) install(seams[i]);
    return problem;
}
} // namespace herd::research
