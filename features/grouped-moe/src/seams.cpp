#include "grouped.hpp"

#include <herd/patch.hpp>
#include "engine.hpp"

#include <dobby.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
using namespace strata::kernels;
using strata::poly::Dev;
using strata::poly::Engine;
using strata::poly::Layer;
namespace gm = herd::grouped_moe;

constexpr char module[] = "grouped-moe";
decltype(&native_mmvq_ids_group) original_group;
decltype(&native_mmvq_ids) original_ids;
decltype(&native_q8_0_mmvq) original_dense;
decltype(&native_mmvq_pair) original_pair;
bool (*original_moe)(Engine*, Layer&, int, int);
void (*original_lin)(Engine*, const Dev&, const float*, float*, int, const void*, int);

// Reuse the engine scratch for both cohort widths. Defer grouping until a
// product actually needs it, since some formats bypass the grouped kernels.
struct RouteCohort { void* buffer; const int32_t* ids; bool ready; };
thread_local RouteCohort* current_route;

bool moe_card(Engine* e, Layer& layer, int index, int rows) {
    const int count = rows * e->n_used_;
    if (rows < 2 || count < 2 || count > gm::max_assignments || !e->d_grp_)
        return original_moe(e, layer, index, rows);
    RouteCohort current{e->d_grp_, e->d_ids_, false};
    struct Restore {
        RouteCohort* previous;
        ~Restore() { current_route = previous; }
    } restore{current_route};
    current_route = &current;
    return original_moe(e, layer, index, rows);
}

void make_groups(const int32_t* ids, int count, void* scratch, void* stream) {
    if (current_route && current_route->ids == ids && current_route->buffer == scratch) return;
    if (scratch && ids && stream && count >= 2 && count <= gm::max_assignments)
        gm::group(ids, count, scratch, stream);
}

bool routed(int type, const MmvqIds& a, int count, int k, int n, void* stream) {
    if (!gm::routed_supported(type, k) || count < 2 || count > gm::max_assignments || n <= 0 || k <= 0 || k % 256 ||
        a.x_every < 1 || a.x_stride % 36 || !a.table || !a.ids || !a.x || !a.y || !stream)
        return original_ids(type, a, count, k, n, stream);
    auto* cohort = current_route && current_route->ids == a.ids ? current_route : nullptr;
    void* buffer = a.group_buf ? a.group_buf : cohort ? cohort->buffer : nullptr;
    if (!buffer) return original_ids(type, a, count, k, n, stream);
    if (cohort && cohort->buffer != buffer) cohort = nullptr;
    MmvqIds grouped = a;
    grouped.group_buf = buffer;
    if (!(cohort ? cohort->ready : a.group_ready)) {
        gm::group(a.ids, count, buffer, stream);
        if (cohort) cohort->ready = true;
    }
    return gm::routed(type, grouped, count, k, n, stream) || original_ids(type, a, count, k, n, stream);
}

bool dense_ok(const void* w, int k, int n, int rows) {
    return w && n > 0 && k > 0 && k % 32 == 0 && rows >= 2 && rows <= gm::max_rows &&
           native_mmvq_multi_exact() && !native_q8_0_packed_lookup(w, nullptr, nullptr, nullptr, nullptr);
}

void dense(const void* w, const void* x, float* y, int k, int n, int rows, void* stream) {
    if (x && y && stream && dense_ok(w, k, n, rows)) gm::dense(w, x, y, k, n, rows, stream);
    else original_dense(w, x, y, k, n, rows, stream);
}

bool pair(int type, const void* a, const void* b, const void* x, float* ya, float* yb,
          int k, int n, int rows, void* stream, int n2) {
    if (type != 8 || !x || !ya || !yb || !stream ||
        !dense_ok(a, k, n, rows) || !dense_ok(b, k, n2 > 0 ? n2 : n, rows))
        return original_pair(type, a, b, x, ya, yb, k, n, rows, stream, n2);
    gm::dense(a, x, ya, k, n, rows, stream, b, yb, n2 > 0 ? n2 : n);
    return true;
}

void lin_raw(Engine* e, const Dev& w, const float* x, float* y, int rows, const void* xq, int rows_per_x) {
    // Below kStageRows, the upstream path would prepare these same Q8_1
    // bytes and split the projection into an 8-row call and a remainder.
    if (w.type != 8 || rows <= 8 || !dense_ok(w.p, w.n_in, w.n_out, rows)) {
        original_lin(e, w, x, y, rows, xq, rows_per_x);
        return;
    }
    if (!xq) {
        native_quantize_q8_1(x, e->q8_, w.n_in * rows, 1, e->st_);
        xq = e->q8_;
    }
    gm::dense(w.p, xq, y, w.n_in, w.n_out, rows, e->st_);
}

// Clang's x86 patch pad is 15-byte NOP + one NOP. The pinned Dobby
// decoder treats 0F 1F as having no ModR/M and can resume in the middle
// of the pad. Normalize the compiler-owned pad before Dobby sees it.
void normalize_hip_pad(void* target, const char* symbol) {
    constexpr unsigned char clang_pad[] = {
        0x66, 0x66, 0x66, 0x66, 0x66, 0x2e, 0x66, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x02, 0x00, 0x00, 0x90,
    };
    unsigned char nops[sizeof(clang_pad)];
    std::memset(nops, 0x90, sizeof(nops));
    if (std::memcmp(target, clang_pad, sizeof(clang_pad)) != 0 ||
        DobbyCodePatch(target, nops, sizeof(nops)) != 0) {
        std::fprintf(stderr, "[herd] grouped-moe: incompatible HIP hook pad for %s\n", symbol);
        std::abort();
    }
}

int register_seams() {
    const struct { const char* symbol; const char* name; void* replacement; void** original; } seams[] = {
        {"_ZN6strata7kernels21native_mmvq_ids_groupEPKiiPvS3_", "grouped-moe.assignments", herd::raw(&make_groups), reinterpret_cast<void**>(&original_group)},
        {"_ZN6strata7kernels15native_mmvq_idsEiRKNS0_7MmvqIdsEiiiPv", "grouped-moe.routed", herd::raw(&routed), reinterpret_cast<void**>(&original_ids)},
        {"_ZN6strata7kernels16native_q8_0_mmvqEPKvS2_PfiiiPv", "grouped-moe.q8", herd::raw(&dense), reinterpret_cast<void**>(&original_dense)},
        {"_ZN6strata7kernels16native_mmvq_pairEiPKvS2_S2_PfS3_iiiPvi", "grouped-moe.q8-pair", herd::raw(&pair), reinterpret_cast<void**>(&original_pair)},
        {"_ZN6strata4poly6Engine8moe_cardERNS0_5LayerEii", "grouped-moe.wide-route", herd::raw(&moe_card), reinterpret_cast<void**>(&original_moe)},
        {"_ZN6strata4poly6Engine7lin_rawERKNS0_3DevEPKfPfiPKvi", "grouped-moe.wide-q8", herd::raw(&lin_raw), reinterpret_cast<void**>(&original_lin)},
    };
    for (const auto& seam : seams) {
        void* target = herd::resolve(seam.symbol);
        if (!target) {
            std::fprintf(stderr, "[herd] grouped-moe: required symbol %s not found\n", seam.symbol);
            std::abort();
        }
        if (std::strncmp(seam.symbol, "_ZN6strata7kernels", sizeof("_ZN6strata7kernels") - 1) == 0)
            normalize_hip_pad(target, seam.symbol);
        (void)herd::add_for(module, seam.name, target, seam.replacement, seam.original, nullptr);
    }
    return std::size(seams);
}
} // namespace

HERD_MODULE(grouped_moe, "grouped-moe", "HIP grouped expert and multi-row Q8_0 decode", nullptr,
            false, nullptr, register_seams, nullptr)
