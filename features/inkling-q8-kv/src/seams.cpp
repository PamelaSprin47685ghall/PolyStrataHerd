#include <herd/patch.hpp>
#include "inkling2.hpp"
#include "rows.hpp"
#include <strata/core/conversation_file.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace {
using namespace strata::poly;
constexpr auto owner = "inkling-q8-kv";
void (*geometry_original)(Inkling2*);
void (*alloc_original)(Inkling2*);
void (*head_original)(Inkling2*, Layer&, int, int);
size_t (*extra_bytes_original)(const Inkling2*);
size_t (*card_row_bytes_original)(const Inkling2*);
void (*save_slots_original)(Inkling2*, int, int, int64_t, uint8_t*);
void (*load_extra_original)(Inkling2*, const uint8_t*, int64_t);
void (*save_card_rows_original)(Inkling2*, int64_t, int64_t, uint8_t*);
void (*load_card_rows_original)(Inkling2*, const uint8_t*, int64_t, int64_t, int64_t, int64_t);
uint64_t (*session_binds_original)(const Engine&);
decltype(&ink_qkv_rows) store_original;
decltype(&ink_attend_rows) attend_original;
int layout_hits, store_hits, attend_hits;

// The mask uses execution order, not the physical slot vector's order.
constexpr uint64_t mini_fp16_visits = 0xe3d00000;  // 20, 22–25, 29–31
uint64_t override_mask;
bool override_visits;

uint64_t visit_mask(const Inkling2* e) {
    if (override_visits) return override_mask;
    if (e->n_layer_ == 24 && e->core_start_ == 6 && e->core_end_ == 18 && e->n_pass_ == 3 &&
        e->n_kv_ == 8 && e->head_dim_ == 128 && e->window_ == 1024)
        return mini_fp16_visits;
    return 0;
}

uint64_t hybrid(const Inkling2* e) {
    if (e->opt_.kv_format != KvFmt::kQ8_0 || e->opt_.batch <= 0 || !e->opt_.draft_model.empty() || e->split_)
        return 0;
    return visit_mask(e);
}

int visit(const Inkling2* e, size_t i) {
    const int il = e->slots_[i].il;
    const int pass = i < size_t(e->n_layer_) ? 0 : 1 + (i - e->n_layer_) / (e->core_end_ - e->core_start_);
    return e->visit_of(il, pass);
}

bool fp16(uint64_t mask, int v) { return (mask >> v) & 1u; }
size_t row_bytes(const Inkling2* e, uint64_t mask, size_t i) {
    return fp16(mask, visit(e, i)) ? size_t(e->n_kv_) * e->head_dim_ * sizeof(uint16_t)
                                   : ink_kvq8_row(e->n_kv_, e->head_dim_);
}

void alloc(Inkling2* e) {
    const uint64_t mask = hybrid(e);
    if (!mask) return alloc_original(e);
    e->ring_ = std::min(e->opt_.max_context, e->window_ + e->rows_);
    e->keep_ = std::min(e->window_, e->ring_);
    float* past = e->state_;
    for (size_t i = 0; i < e->slots_.size(); ++i) {
        auto& s = e->slots_[i];
        if (!e->runs(s.il)) continue;
        s.past = past;
        past += e->past_floats();
        const size_t row = row_bytes(e, mask, i);
        const auto plane = [&] {
            return static_cast<uint16_t*>(e->blocks_[s.il].swa
                ? e->seq_alloc(size_t(e->ring_) * row, "the attention cache") : e->kv_alloc(row, 1));
        };
        s.keys = plane();
        s.vals = plane();
    }
}

void head(Inkling2* e, Layer& l, int il, int n) {
    const int pass = il == e->lo_ && il != e->core_start_ ? 0 : e->pass_of(il);
    if (const auto mask = hybrid(e); !mask || !fp16(mask, e->visit_of(il, pass))) return head_original(e, l, il, n);
    // The pinned head passes kvq8_ by value into every scalar, window, batch,
    // and recorded CUDA launch. Slot geometry and scratch remain unchanged.
    struct Restore {
        bool& q8;
        ~Restore() { q8 = true; }
    } restore{e->kvq8_};
    e->kvq8_ = false;
    head_original(e, l, il, n);
}

size_t extra_bytes(const Inkling2* e) {
    const uint64_t mask = hybrid(e);
    if (!mask) return extra_bytes_original(e);
    size_t bytes = 0;
    for (size_t i = 0; i < e->slots_.size(); ++i)
        if (e->blocks_[e->slots_[i].il].swa) bytes += row_bytes(e, mask, i);
    return bytes * 2 * e->keep_;
}

size_t card_row_bytes(const Inkling2* e) {
    const uint64_t mask = hybrid(e);
    if (!mask) return card_row_bytes_original(e);
    size_t bytes = 0;
    for (size_t i = 0; i < e->slots_.size(); ++i)
        if (!e->blocks_[e->slots_[i].il].swa) bytes += row_bytes(e, mask, i);
    return bytes * 2;
}

void check(cudaError_t status, const char* op) {
    if (status != cudaSuccess) throw std::runtime_error(std::string("inkling-q8-kv: ") + op + ": " + cudaGetErrorString(status));
}

template <class F> void window(const Inkling2* e, int64_t pos, F&& f) {
    for (int64_t p = std::max<int64_t>(0, pos - e->keep_); p < pos;) {
        const int64_t at = p % e->ring_, n = std::min<int64_t>(pos - p, e->ring_ - at);
        f(size_t(p - (pos - e->keep_)), size_t(at), size_t(n));
        p += n;
    }
}

void save_slots(Inkling2* e, int il, int pass, int64_t pos, uint8_t* dst) {
    const uint64_t mask = hybrid(e);
    if (!mask) return save_slots_original(e, il, pass, pos, dst);
    const auto stream = static_cast<cudaStream_t>(e->st_);
    const size_t only = pass < 0 ? e->slots_.size() : size_t(e->slot_of(il, pass));
    auto* out = dst + e->state_n_ * sizeof(float);
    for (size_t i = 0; i < e->slots_.size(); ++i) {
        const auto& s = e->slots_[i];
        const bool swa = e->blocks_[s.il].swa;
        const size_t row = swa ? row_bytes(e, mask, i) : 0;
        if (s.il == il && s.past && (pass < 0 || i == only)) {
            check(cudaMemcpyAsync(dst + size_t(s.past - e->state_) * sizeof(float), s.past,
                                  e->past_floats() * sizeof(float), cudaMemcpyDeviceToHost, stream), "save state");
            if (swa) {
                auto* plane = out;
                for (const uint16_t* cache : {s.keys, s.vals}) {
                    std::memset(plane, 0, size_t(e->keep_) * row);
                    window(e, pos, [&](size_t place, size_t at, size_t n) {
                        check(cudaMemcpyAsync(plane + place * row, reinterpret_cast<const uint8_t*>(cache) + at * row,
                                              n * row, cudaMemcpyDeviceToHost, stream), "save window");
                    });
                    plane += size_t(e->keep_) * row;
                }
            }
        }
        out += 2 * size_t(e->keep_) * row;
    }
}

void load_extra(Inkling2* e, const uint8_t* src, int64_t pos) {
    const uint64_t mask = hybrid(e);
    if (!mask) return load_extra_original(e, src, pos);
    for (size_t i = 0; i < e->slots_.size(); ++i) {
        const auto& s = e->slots_[i];
        if (!e->blocks_[s.il].swa) continue;
        const size_t row = row_bytes(e, mask, i);
        for (auto* cache : {s.keys, s.vals}) {
            if (cache) window(e, pos, [&](size_t place, size_t at, size_t n) {
                check(cudaMemcpy(reinterpret_cast<uint8_t*>(cache) + at * row, src + place * row, n * row,
                                 cudaMemcpyHostToDevice), "restore window");
            });
            src += size_t(e->keep_) * row;
        }
    }
}

void save_card_rows(Inkling2* e, int64_t first, int64_t n, uint8_t* dst) {
    const uint64_t mask = hybrid(e);
    if (!mask) return save_card_rows_original(e, first, n, dst);
    if (first < 0 || n < 0 || first + n > e->opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    check(cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_)), "save rows");
    for (size_t i = 0; i < e->slots_.size(); ++i) {
        const auto& s = e->slots_[i];
        if (e->blocks_[s.il].swa || !s.keys || n == 0) continue;
        const size_t row = row_bytes(e, mask, i);
        for (const auto* cache : {s.keys, s.vals}) {
            check(cudaMemcpy(dst, reinterpret_cast<const uint8_t*>(cache) + size_t(first) * row,
                             size_t(n) * row, cudaMemcpyDeviceToHost), "save rows");
            dst += size_t(n) * row;
        }
    }
}

void load_card_rows(Inkling2* e, const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    const uint64_t mask = hybrid(e);
    if (!mask) return load_card_rows_original(e, src, from, count, first, n);
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > e->opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    e->cover(first + n);
    check(cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_)), "restore rows");
    for (size_t i = 0; i < e->slots_.size(); ++i) {
        const auto& s = e->slots_[i];
        if (e->blocks_[s.il].swa || !s.keys || n == 0) continue;
        const size_t row = row_bytes(e, mask, i);
        for (auto* cache : {s.keys, s.vals}) {
            check(cudaMemcpy(reinterpret_cast<uint8_t*>(cache) + size_t(first) * row,
                             src + size_t(first - from) * row, size_t(n) * row, cudaMemcpyHostToDevice), "restore rows");
            src += size_t(count) * row;
        }
    }
}

uint64_t bind_hybrid_session(const Engine& e) {
    const uint64_t base = session_binds_original(e);
    const auto* ink = dynamic_cast<const Inkling2*>(&e);
    const uint64_t mask = ink ? hybrid(ink) : 0;
    if (!mask) return base;
    // Equal bit counts can give equal byte counts but different slot layouts.
    strata::core::SessionIdentityBuilder hash(base);
    hash.u64("inkling-fp16-visits", mask);
    return hash.digest();
}

void geometry(Inkling2* e) {
    if (e->opt_.kv_format != KvFmt::kQ8_0 || e->opt_.batch <= 0 || !e->opt_.draft_model.empty() || e->split_) {
        geometry_original(e);
        return;
    }
    // Let upstream enforce the batch and model geometry constraints before
    // activating Q8. Engine opens scratch and all sequence buffers afterwards.
    e->opt_.kv_format = KvFmt::kFp16;
    geometry_original(e);
    if ((e->head_dim_ != 64 && e->head_dim_ != 128) || e->n_rel_ < 1 || e->n_rel_ > 32 ||
        e->n_kv_ < 1 || e->n_head_ % e->n_kv_ || e->n_head_ / e->n_kv_ > 4)
        throw std::runtime_error("inkling-q8-kv: unsupported CUDA rows geometry");
    if (const char* v = std::getenv("STRATA_KV_INT8"); v && std::atoi(v) != 0)
        throw std::runtime_error("inkling-q8-kv: STRATA_KV_INT8 is not supported with multi-sequence Q8");
    const uint64_t mask = visit_mask(e);
    if (mask && (e->slots_.size() > 64 ||
                 (e->slots_.size() < 64 && mask >> e->slots_.size())))
        throw std::runtime_error("inkling-q8-kv: FP16 visit mask exceeds model geometry");
    e->opt_.kv_format = KvFmt::kQ8_0;
    e->kvq8_ = true;
    std::atomic_ref(layout_hits).fetch_add(1, std::memory_order_relaxed);
    if (std::getenv("HERD_SEAM_TRACE"))
        std::fprintf(stderr, "[herd] %s: %d sequences, %zu visits, %zu Q8 bytes/plane row, FP16 mask=%llx\n", owner,
                     e->opt_.batch + 1, e->slots_.size(), e->kv_row(), static_cast<unsigned long long>(mask));
}

void store(const InkQkv& q, const InkQkvRows& r, int n, void* s) {
    if (!q.kvq8) return store_original(q, r, n, s);
    herd::inkling_q8::store_rows(q, r, n, s);
    std::atomic_ref(store_hits).fetch_add(1, std::memory_order_relaxed);
}

void attend(const InkAttn& a, const InkAttnRows& r, void* s) {
    if (!a.kvq8) return attend_original(a, r, s);
    herd::inkling_q8::attend_rows(a, r, s);
    std::atomic_ref(attend_hits).fetch_add(1, std::memory_order_relaxed);
}

template <class Function>
void add(const char* name, const char* symbol, Function replacement, Function& original, int& hits) {
    void* target = herd::resolve(symbol);
    if (!target) {
        std::fprintf(stderr, "[herd] %s: unresolved %s\n", owner, symbol);
        std::abort();
    }
    (void)herd::add_for(owner, name, target, herd::raw(replacement), reinterpret_cast<void**>(&original), &hits);
}

int register_seams() {
    // The loader has resolved the selected set, but has not installed any
    // hooks yet. CUDA TurboQuant's native mode claims neither rows entry.
    if (const char* layout = std::getenv("HERD_TQ_KV"); layout && *layout && std::strcmp(layout, "none") != 0) {
        for (const auto& module : herd::module_states()) {
            if (module.status != herd::ModuleStatus::Disabled && std::strcmp(module.name, "turboquant-kv") == 0) {
                std::fprintf(stderr, "[herd] %s conflicts with turboquant-kv (HERD_TQ_KV=%s): both own Inkling CUDA KV row hooks\n",
                             owner, layout);
                return -1;
            }
        }
    }
    if (const char* mask = std::getenv("HERD_INKLING_FP16_VISITS")) {
        const auto* end = mask + std::strlen(mask);
        const auto parsed = std::from_chars(mask, end, override_mask, 16);
        if (parsed.ec != std::errc{} || parsed.ptr != end) {
            std::fprintf(stderr, "[herd] %s: invalid hexadecimal HERD_INKLING_FP16_VISITS\n", owner);
            return -1;
        }
        override_visits = true;
    }
    if (!override_visits || override_mask) {
        static int visits[9];
        add("inkling-q8-kv.session_binds", "_ZN12_GLOBAL__N_1L13session_bindsERKN6strata4poly6EngineE",
            bind_hybrid_session, session_binds_original, visits[8]);
        add("inkling-q8-kv.alloc", "_ZN6strata4poly8Inkling212alloc_cachesEv", alloc, alloc_original, visits[0]);
        add("inkling-q8-kv.head", "_ZN6strata4poly8Inkling210layer_headERNS0_5LayerEii", head, head_original, visits[1]);
        add("inkling-q8-kv.extra_bytes", "_ZNK6strata4poly8Inkling211extra_bytesEv", extra_bytes, extra_bytes_original, visits[2]);
        add("inkling-q8-kv.card_row_bytes", "_ZNK6strata4poly8Inkling214card_row_bytesEv", card_row_bytes, card_row_bytes_original, visits[3]);
        add("inkling-q8-kv.save_slots", "_ZN6strata4poly8Inkling210save_slotsEiilPh", save_slots, save_slots_original, visits[4]);
        add("inkling-q8-kv.load_extra", "_ZN6strata4poly8Inkling210load_extraEPKhl", load_extra, load_extra_original, visits[5]);
        add("inkling-q8-kv.save_card_rows", "_ZN6strata4poly8Inkling214save_card_rowsEllPh", save_card_rows, save_card_rows_original, visits[6]);
        add("inkling-q8-kv.load_card_rows", "_ZN6strata4poly8Inkling214load_card_rowsEPKhllll", load_card_rows, load_card_rows_original, visits[7]);
    }
    add("inkling-q8-kv.geometry", "_ZN6strata4poly8Inkling213load_geometryEv", geometry, geometry_original, layout_hits);
    add("inkling-q8-kv.store_rows", "_ZN6strata4poly12ink_qkv_rowsERKNS0_6InkQkvERKNS0_10InkQkvRowsEiPv",
        store, store_original, store_hits);
    add("inkling-q8-kv.attend_rows", "_ZN6strata4poly15ink_attend_rowsERKNS0_7InkAttnERKNS0_11InkAttnRowsEPv",
        attend, attend_original, attend_hits);
    return 1;
}
}
HERD_MODULE(inkling_q8_kv, "inkling-q8-kv", "Hybrid FP16/Q8_0 KV for concurrent Inkling CUDA sequences",
            nullptr, false, nullptr, register_seams, nullptr)
