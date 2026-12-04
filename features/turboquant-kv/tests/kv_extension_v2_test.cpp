#include <herd_kv/kv_extension.hpp>

using namespace herd::kv;
int main() {
    ExtensionRegistryV2 registry;
    struct State { uint64_t capacity = 0, discarded = 0; } state;
    ExtensionV2 mock{};
    mock.abi_version = extension_abi_v2;
    mock.size = sizeof(mock);
    mock.context = &state;
    mock.on_alloc = [](void* p, const VisitV2& v, uint64_t cap) {
        if (v.model != Model::inkling2 || v.visit_slot != 29) return Status::unsupported;
        static_cast<State*>(p)->capacity = cap;
        return Status::ok;
    };
    mock.on_rollback = [](void* p, const VisitV2&, Range r) {
        static_cast<State*>(p)->discarded = r.first + r.count;
        return Status::ok;
    };
    mock.decode_attend = [](void*, const AttentionV2& a) {
        if (a.visit.layout != KvLayout::saw4k4v || a.query_rows.first != 12) return Status::unsupported;
        *a.output = 7.f;
        return Status::ok;
    };
    if (registry.add("HERD_HACHI", mock) != Status::ok || registry.add("HERD_HACHI", mock) != Status::invalid)
        return 1;
    registry.seal();
    const auto* p = registry.find("HERD_HACHI");
    if (!p || registry.find("HERD_BFLA") || registry.add("HERD_BFLA", mock) != Status::busy) return 2;
    AttentionV2 request{};
    request.visit.model = Model::inkling2;
    request.visit.layout = KvLayout::saw4k4v;
    request.visit.visit_slot = 29;
    request.query_rows = {12, 1};
    float out = 0;
    request.output = &out;
    if (p->on_alloc(p->context, request.visit, 32) != Status::ok ||
        p->decode_attend(p->context, request) != Status::ok ||
        p->on_rollback(p->context, request.visit, {13, 2}) != Status::ok) return 3;
    return out == 7.f && state.capacity == 32 && state.discarded == 15 ? 0 : 4;
}
