#pragma once
// Private CPU protocol for exact q400 only; no enabled route/device attestation.
#include "stage3_sparse_handoff_host.hpp"
#include <cstring>
#include <functional>
#include <vector>

namespace herd::bfla_v2::stage3::q400_projection {
using handoff_host::Domain;
using handoff_host::Heads;
using handoff_host::Path;
constexpr size_t first=384, rows=128, query=400, layer=3, horizon=401;
constexpr size_t stride=q_heads*width, offset=(query-first)*stride, elements=rows*stride;
static_assert(offset==65536 && elements==524288 && sizeof(float)==4);
struct Projection {
    const void* engine;
    const void* weight; // address of exact B.wo Dev object, not merely data
    const float* input;
    float* output;
    int n;
    const void* xq;
    int rows_per_x;
};
struct Candidate {
    Domain domain;
    size_t causal_exclusive;
    Heads heads;
    std::array<float,stride> gated; // detached one row *after* independently correct native gate
};
inline bool exact_domain(Domain d) {
    return d.engine && d.block && d.stream && d.revision && d.first==first &&
           d.rows==rows && d.query==query && d.layer==layer;
}
class Scope {
public:
    Scope(Domain scope, const void* wo, const float* stock, float* ao)
        : scope_(scope),wo_(wo),stock_(stock),ao_(ao) {
        if (!exact_domain(scope) || !wo || !stock || !ao || stock==ao)
            throw std::invalid_argument("invalid exact q400 projection domain");
    }
    Scope(const Scope&)=delete;
    Scope& operator=(const Scope&)=delete;

    // The observer must prove the scope includes one completed store,
    // native reader and stock gate before this call. The CPU test supplies a
    // modeled readiness callback; neither a pointer nor bool attests GPU IO.
    // Projection callback consumes the host input synchronously. A real
    // stream adapter would have to retain scratch through last WO read.
    template<class VerifyReady,class Project>
    Path finish(Domain observed, Projection call, size_t stock_extent,
                const Candidate* candidate, VerifyReady&& ready, Project&& project) {
        if (terminal_) throw std::logic_error("q400 projection already terminal");
        terminal_=true;
        if (!(observed==scope_) || call.engine!=scope_.engine || call.weight!=wo_ ||
                call.input!=stock_ || call.output!=ao_ || call.n!=int(rows) ||
                call.xq || call.rows_per_x || stock_extent!=elements ||
                !std::invoke(ready,scope_))
            throw std::invalid_argument("wrong or unverified stock q400 projection");
        if (!candidate || !(candidate->domain==scope_) ||
                candidate->causal_exclusive!=horizon ||
                candidate->heads!=handoff_host::native_heads() ||
                !handoff_host::finite(candidate->gated)) {
            std::invoke(project,call);
            return Path::original;
        }
        std::vector<float> shadow(elements);
        std::memcpy(shadow.data(),stock_,elements*sizeof(float));
        std::memcpy(shadow.data()+offset,candidate->gated.data(),stride*sizeof(float));
        call.input=shadow.data();
        std::invoke(project,call);
        return Path::hypothetical;
    }
private:
    Domain scope_;
    const void* wo_;
    const float* stock_;
    float* ao_;
    bool terminal_=false;
};
} // namespace herd::bfla_v2::stage3::q400_projection
