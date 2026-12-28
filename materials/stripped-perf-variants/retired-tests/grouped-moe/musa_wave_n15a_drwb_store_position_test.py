#!/usr/bin/env python3
"""Exercise the production DRWB planner, graph executor and Qwen4 store seam."""

import os
import pathlib
import re
import runpy
import subprocess
import tempfile
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[3]
MOE = ROOT / "features/grouped-moe/src/seams.cpp"
TQ = ROOT / "features/turboquant-kv/src/seams_cuda.cpp"
Q4 = ROOT / "third_party/upstream/engine/src/poly/qwen4.cpp"
PARSER = pathlib.Path(__file__).with_name("musa_wave_m10n3_drwb_and_ring4_test.py")
READY = "herd_q4_saw4_draft_rows_ready"
AXES = "musa_q4_draft_index_needs_axes"


HOST = r'''
#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#define __MUSA_BUILD__ 1

void demand(bool ok, const char* cause) {
    if (!ok) throw std::runtime_error(cause);
}

// Model the launch boundary. Capture collects commands, not results. A replay
// reads the current contents of the same device addresses without calling the
// host model again or retaining its stack arrays.
struct Program { std::vector<std::function<void()>> jobs; };
enum class Fault { none, begin, end, instantiate, launch };
Fault fault = Fault::none;
std::vector<std::unique_ptr<Program>> graph_storage;
Program* capture = nullptr;
Program* retired = nullptr;
std::map<Program*, int> destroys;
int begins = 0, executions = 0, h2d = 0, legacy = 0;
struct HotOps { int sync = 0, fill = 0, mark = 0; } hot;

void submit(std::function<void()> job) {
    if (capture) capture->jobs.push_back(std::move(job));
    else job();
}

using cudaStream_t = void*;
using cudaEvent_t = void*;
using cudaGraph_t = Program*;
using cudaGraphExec_t = Program*;
constexpr int cudaSuccess = 0, cudaStreamCaptureModeRelaxed = 0;
constexpr int cudaEventDisableTiming = 0, cudaMemcpyHostToDevice = 1;
int device = 0;
int cudaGetDevice(int* d) { *d = device; return cudaSuccess; }
int cudaSetDevice(int d) { device = d; return cudaSuccess; }
int cudaGetLastError() { return cudaSuccess; }
int cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
int cudaMemGetInfo(size_t* free, size_t* total) { *free = *total = size_t(16) << 30; return cudaSuccess; }
int cudaEventCreateWithFlags(cudaEvent_t* out, int) {
    static int event;
    *out = &event;
    return cudaSuccess;
}
int cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
int cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
int cudaMemcpyAsync(void* dst, const void* src, size_t bytes, int kind, cudaStream_t) {
    demand(!capture && kind == cudaMemcpyHostToDevice, "staging moved into capture");
    ++h2d;
    std::memcpy(dst, src, bytes);
    return cudaSuccess;
}
Program* new_program() {
    graph_storage.push_back(std::make_unique<Program>());
    return graph_storage.back().get();
}
int cudaStreamBeginCapture(cudaStream_t, int) {
    ++begins;
    if (fault == Fault::begin) return 1;
    demand(!capture, "nested capture");
    capture = new_program();
    return cudaSuccess;
}
int cudaStreamEndCapture(cudaStream_t, cudaGraph_t* graph) {
    *graph = capture;
    capture = nullptr;
    return fault == Fault::end ? 1 : cudaSuccess;
}
int cudaGraphDestroy(cudaGraph_t graph) { graph->jobs.clear(); return cudaSuccess; }
int cudaGraphExecDestroy(cudaGraphExec_t exec) {
    demand(!exec->jobs.empty(), "recording destroyed twice");
    ++destroys[exec];
    retired = exec;
    return cudaGraphDestroy(exec);
}
int cudaGraphInstantiateWithFlags(cudaGraphExec_t* exec, cudaGraph_t graph, int) {
    if (fault == Fault::instantiate) return 1;
    *exec = retired ? retired : new_program();
    retired = nullptr;
    (*exec)->jobs = graph->jobs;
    return cudaSuccess;
}
int cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t) {
    if (fault == Fault::launch) return 1;
    ++executions;
    for (const auto& job : exec->jobs) job();
    return cudaSuccess;
}

// The graph diagnostics are not enabled in these tests.
using musaGraphNode_t = void*;
using musaGraphNodeType = int;
constexpr int musaSuccess = 0, musaGraphNodeTypeKernel = 0;
struct Dim { unsigned x, y, z; };
struct musaKernelNodeParams { void* func; Dim gridDim, blockDim; };
struct musaFuncAttributes { size_t localSizeBytes, sharedSizeBytes; int numRegs; };
int musaGraphGetNodes(cudaGraph_t, musaGraphNode_t*, size_t*) { throw std::logic_error("audit not requested"); }
int musaGraphNodeGetType(musaGraphNode_t, musaGraphNodeType*) { return 1; }
int musaGraphKernelNodeGetParams(musaGraphNode_t, musaKernelNodeParams*) { return 1; }
int musaFuncGetAttributes(musaFuncAttributes*, const void*) { return 1; }

namespace strata::poly {
constexpr int Room = 128, Seqs = 8, Emb = 8, HC = 4, Hidden = HC * Emb, Width = 512;
constexpr int8_t Untouched = -13;
constexpr int NoScale = 0xccdd, NoIndex = -51;
struct Image { int64_t at; int n, nx; };
struct Dev { const void* p = nullptr; float scale = 1.f; };
const float* fp(const Dev& d) { return static_cast<const float*>(d.p); }
enum class KvFmt { kQ8_0, native };
struct RowCaches { static constexpr int kMax = 32; };
struct Q4IdxSeqs { float* raw_ring[32]{}; float* pool[32]{}; };
struct Tape {
    std::array<int8_t, Room> k, v;
    std::array<uint16_t, Room> ks, vs;
    std::array<int, Room> writes{};
    Tape() { k.fill(Untouched); v.fill(Untouched); ks.fill(NoScale); vs.fill(NoScale); }
};
struct Slot {
    int64_t pos = 0, kv_rows = Room, kv_reach = 0;
    std::vector<Image> images;
    Tape kv[2];
    std::array<float, 3 * Hidden> hn{};
    std::array<float, Room> raw, pool;
    Slot() { raw.fill(NoIndex); pool.fill(NoIndex); }
};
struct Engine {
    virtual ~Engine() = default;
    struct Row { int seq; int64_t pos; float* snap; };
    struct Options { bool dump = false, graphs = true; int max_context = Room, kv_resident = 0; KvFmt kv_format = KvFmt::kQ8_0; } opt_;
    int device_ = 1, bound_ = 1, n_rows_of_ = 0;
    int64_t pos_ = 0, kv_rows_ = Room, kv_reach_ = 0;
    bool recording_ = false, recorded_ = false;
    const Row* rows_of_ = nullptr;
    void* st_ = this;
    std::vector<void*> graphs_;
    std::map<std::vector<int>, void*> step_passes_;
    std::map<void*, int> rec_made_;
    int rec_call_ = 0;
    int holds = 0, covers = 0;
    void drop_recordings() { throw std::logic_error("unexpected eviction"); }
    void hold(int s);
    void cover(int64_t) { ++covers; }
    int bound() const { return bound_; }
    int room(int) const { return Room; }
    int sequences() const { return Seqs; }
};
struct Qwen4 : Engine {
    struct Block {
        Dev wk, wv, k_norm, hc_attn, idx_k_proj, idx_k_norm;
        bool gdn = false;
        int idx_block = 0;
        int8_t *k_codes = nullptr, *v_codes = nullptr;
        uint16_t *k_scales = nullptr, *v_scales = nullptr;
        float *idx_raw_ring = nullptr, *idx_pool = nullptr;
    };
    std::array<Slot, Seqs> slot;
    std::array<Block, 2> blocks_;
    std::vector<Image> images_;
    bool block_layer_ = true, prompt_scratch_ = false, prompt_lent_ = false, work_lent_ = false, whole_rec_ = false;
    bool main_hot = false;
    int n_layer_ = 1, rows_ = 24, buf_rows_ = 24, hc_ = HC, n_embd_ = Emb, hc_dim_ = Hidden, n_vocab_ = 256;
    int head_dim_ = Width / 2, n_kv_ = 2, n_rot_ = 128, idx_dim_ = 128, sections_ = 1;
    int64_t ahead_pos_ = 0;
    float theta_scale_ = 1.f, rms_eps_ = 1e-6f;
    float norm = 1.f;
    Dev d_enorm_{&norm}, d_hnorm_{&norm}, d_proj_;
    std::array<long long, 8> device_at{};
    std::array<float, 24 * Emb> hr{};
    std::array<float, 4 * Emb> cur{}, xn{}, idx{};
    std::array<float, 4 * Hidden * 2> gx{};
    std::array<float, 4 * Hidden> r{};
    std::array<float, 4 * Width> kraw{}, k{}, v{};
    float *h_r_ = hr.data(), *cur_ = cur.data(), *gr_xn_ = gx.data(), *r_ = r.data(), *xn_ = xn.data();
    float *hn_ = nullptr, *gr_inj_attn_ = xn.data(), *idx_kraw_ = idx.data();
    float *kraw_ = kraw.data(), *k_ = k.data(), *v_ = v.data();
    void *xq_ = nullptr, *ev_hr_ = nullptr;
    long long* at_ = device_at.data();
    Qwen4();
    void bind_buffers();
    bool basinkv_on() const noexcept { return false; }
    int kv_ring() const noexcept { return 0; }
    bool can_record(int) const { return true; }
    int head_key(int layer, int n) const { return layer * 8 + n + int(pos_ / Room); }
    int hc_dim() const { return Hidden; }
    void turn_of(int64_t p, int32_t* thw) const;
    int64_t turn(int64_t p) const;
    const Image* image_at(int64_t p) const {
        for (const auto& image : images_) if (image.at <= p && p < image.at + image.n) return &image;
        return nullptr;
    }
    const int32_t* turns(int64_t p, int, int64_t* first) {
        *first = turn(p);
        demand(!image_at(p), "unexpected image key in scalar store");
        return nullptr;
    }
    float* seq_state(int s, const float*) { return slot[s].hn.data(); }
    void* seq_buf(int s, const void* p);
    void input(int32_t tok, int64_t p, float* dst) { dst[0] = float(tok); dst[1] = float(p); }
    void embed(int32_t tok, float* dst) { dst[0] = float(tok); dst[1] = 0.f; }
    void lin(const Dev& w, const float* src, float* dst, int n);
    bool lin_mixed(const Dev* const*, float* const*, int, int) { return false; }
    void lin_pair(const Dev&, const Dev&, const float* src, float* kr, float* val, int n, void*) {
        submit([=] {
            for (int j = 0; j < n; ++j) {
                kr[j * Width] = src[j * Emb];
                val[j * Width] = src[j * Emb] + 1.f;
            }
        });
    }
    void gr_read(const Dev&, const float* src, float* dst, void*, float*, int n) {
        submit([=] { for (int j = 0; j < n; ++j) dst[j * Emb] = src[j * Hidden]; });
    }
    void attn_store(Block& b, int64_t p, int n);
    void block_rows(int64_t p, int n);
};

// Match base-pointer identities across slots. No row or owner selection is
// implemented here; those arguments must come from the production planner.
void* Qwen4::seq_buf(int s, const void* p) {
    for (int layer = 0; layer < int(blocks_.size()); ++layer) {
        auto& from = slot[bound_].kv[layer];
        auto& to = slot[s].kv[layer];
        if (p == from.k.data()) return to.k.data();
        if (p == from.v.data()) return to.v.data();
        if (p == from.ks.data()) return to.ks.data();
        if (p == from.vs.data()) return to.vs.data();
    }
    if (p == slot[bound_].raw.data()) return slot[s].raw.data();
    if (p == slot[bound_].pool.data()) return slot[s].pool.data();
    throw std::logic_error("unowned sequence buffer");
}
void Engine::hold(int s) {
    ++holds;
    bound_ = s;
    static_cast<Qwen4&>(*this).bind_buffers();
}
Qwen4::Qwen4() {
    for (int s = 0; s < Seqs; ++s) {
        auto& q = slot[s];
        q.pos = 36 + 8 * s;
        for (int i = 0; i < 3; ++i)
            std::fill_n(q.hn.data() + i * Hidden, Hidden, float(10 * s + i));
    }
    bind_buffers();
}
void Qwen4::bind_buffers() {
    auto& q = slot[bound_];
    pos_ = q.pos;
    images_ = q.images;
    hn_ = q.hn.data();
    for (int layer = 0; layer < int(blocks_.size()); ++layer) {
        auto& b = blocks_[layer];
        b.k_codes = q.kv[layer].k.data(); b.v_codes = q.kv[layer].v.data();
        b.k_scales = q.kv[layer].ks.data(); b.v_scales = q.kv[layer].vs.data();
        b.idx_raw_ring = q.raw.data(); b.idx_pool = q.pool.data();
    }
}
void Qwen4::lin(const Dev& w, const float* src, float* dst, int n) {
    const bool proj = &w == &d_proj_;
    submit([=] {
        for (int j = 0; j < n; ++j) dst[j * Emb] = src[j * (proj ? 2 * Emb : Emb)];
    });
}
int64_t key_turn[4]{};
void head_norm_rope(const float* kr, int, const float*, float* k, int, int, int,
                    float, int64_t first, int n, float, void*, const float*, const int32_t*, int,
                    const long long* at) {
    submit([=] {
        for (int j = 0; j < n; ++j) { k[j * Width] = kr[j * Width]; key_turn[j] = (at ? *at : first) + j; }
    });
}
void head_norm_rope_rows(const float* kr, int, const float*, float* k, int, int, int,
                         float, int n, float, void*, int, const long long* at) {
    submit([=] {
        for (int j = 0; j < n; ++j) { k[j * Width] = kr[j * Width]; key_turn[j] = at[2 * j]; }
    });
}
void q4_idx_store_pool_seqs(const float* idx, const float*, Q4IdxSeqs seq, const long long* at,
                            int, int block, int, float, int, int n, float, void*) {
    submit([=] {
        for (int j = 0; j < n; ++j) {
            const auto p = at[2 * j];
            demand(0 <= p && p < Room, "index store outside slot");
            seq.raw_ring[j][p] = idx[j * Emb];
            if (p % block == block - 1) seq.pool[j][p / block] = float(at[2 * j + 1] - block + 1);
        }
    });
}
void copy2(const float* from, float* to, int n, const float*, float*, int, void*) {
    submit([=] { std::copy_n(from, n, to); });
}
} // namespace strata::poly
using namespace strata::poly;

enum class KvLayout { saw4k4v, turbo4k3v };
KvLayout layout = KvLayout::saw4k4v;
constexpr uint8_t kHotTailSync = 0;
using RowCaches = strata::poly::RowCaches;
std::map<void*, Tape*> tapes;
void encode(int8_t* k, uint16_t* ks, int8_t* v, uint16_t* vs, const float* x, const float* y, int r, int64_t p) {
    demand(0 <= p && p < Room, "KV store outside slot");
    k[p] = int8_t(x[r * Width]); v[p] = int8_t(y[r * Width]);
    ks[p] = uint16_t(key_turn[r]); vs[p] = uint16_t(key_turn[r] + 200);
    ++tapes.at(k)->writes[p];
}

namespace herd::saw4 {
struct RowCaches { int8_t* codes[32]{}; uint16_t* scales[32]{}; };
void store_kv_rows(const float* k, const float* v, RowCaches keys, RowCaches vals,
                    int width, int n, const long long* at, void*) {
    demand(width == Width, "multi-row KV width is not the vector width");
    submit([=] {
        for (int j = 0; j < n; ++j)
            encode(keys.codes[j], keys.scales[j], vals.codes[j], vals.scales[j], k, v, j, at[2 * j]);
    });
}
void saw4_fill_hot_from_kv_musa(const float*, const float*, uint16_t*, uint16_t*, int, int64_t, int,
                               const long long*, void*) { ++hot.fill; }
}
bool q4_hot_tail_ptrs(const Qwen4* e, int il, int, uint16_t*& k, uint16_t*& v) {
    static uint16_t planes[2];
    if (!e->main_hot || il < 0 || il >= e->n_layer_) return false;
    k = &planes[0]; v = &planes[1];
    return true;
}
void q4_hot_tail_sync_all_layers(Qwen4*, int, int64_t) { ++hot.sync; }
void q4_hot_tail_set_state(Qwen4*, int, uint8_t) { ++hot.mark; }

namespace gm {
struct SymMtpHPtrs { const float* p[4]; };
struct ImmaU8Meta {};
struct ImmaEhHPtrs4 { const float* p[4]; };
struct ImmaCompactX {};
bool sym_ep2_is_ready() { return false; }
void sym_ep2_sync_peer(int) { throw std::logic_error("unexpected peer sync"); }
void* imma_lookup_decode_scratch(Engine*, size_t* b) { if (b) *b = 0; return nullptr; }
const ImmaU8Meta* imma_lookup_u8(const void*) { return nullptr; }
bool imma_u8_eh_concat_compact_4096_ptrs(const float*, ImmaEhHPtrs4, const float*, const float*,
                                         int, int, int, float, void*, size_t, void*, ImmaCompactX*) { return false; }
bool imma_u8_decode_prequant(const ImmaU8Meta&, const ImmaCompactX&, float*, void*, float) { return false; }
long long* sym_pp_host_at(int, int slot, size_t n) {
    static long long hosts[8][8]{};
    demand(2 <= slot && slot < 8 && n <= 8, "wrong staging arena");
    return hosts[slot];
}
void sym_pp_wait_h2d_done(int, int) {}
void sym_pp_mark_h2d_done(int, int, void*) {}
bool sym_mtp_eh_concat_ptrs(const float* cur, SymMtpHPtrs hn, const float*, const float*,
                             float* out, int emb, int hc, int m, float, void*) {
    submit([=] {
        for (int r = 0; r < m; ++r) out[2 * emb * hc * r] = cur[emb * r] + hn.p[r][0];
    });
    return true;
}
}
static inline size_t imma_work_scratch_bytes(size_t n) noexcept { return n; }
static inline int64_t& seq_pos_ref(Qwen4* e, int s) noexcept {
    return (s == e->bound_) ? e->pos_ : e->slot[size_t(s)].pos;
}
static inline int64_t seq_kv_rows_val(const Qwen4* e, int s) noexcept {
    return (s == e->bound_) ? e->kv_rows_ : e->slot[size_t(s)].kv_rows;
}
static inline bool seq_kv_empty(const Qwen4*, int) noexcept { return false; }
static inline int64_t& seq_kv_reach_ref(Qwen4* e, int s) noexcept {
    return (s == e->bound_) ? e->kv_reach_ : e->slot[size_t(s)].kv_reach;
}
static inline const std::vector<strata::poly::Image>& seq_images_ref(const Qwen4* e, int s) noexcept {
    return (s == e->bound_) ? e->images_ : e->slot[size_t(s)].images;
}
static inline int seq_room_key_for(int64_t pos, int n) noexcept {
    int key = 0;
    for (int64_t r = 1024; r < pos + n; r *= 2) ++key;
    return key;
}
static inline int seq_room_for(const Engine* e, int64_t pos, int n) noexcept {
    return int(std::min<int64_t>(int64_t(1024) << seq_room_key_for(pos, n), e->opt_.max_context));
}
void q4_mtp_eh_concat(const float* cur, const float* hn, const float*, const float*, float* out,
                       int emb, int hc, int m, float, void*) {
    demand(m == 1, "unexpected single-slot fixture shape");
    (void)gm::sym_mtp_eh_concat_ptrs(cur, {{hn}}, nullptr, nullptr, out, emb, hc, m, 0.f, nullptr);
}
int g_moe_xn_cache, g_deferred_shared;
bool g_allow_defer_moe_combine;
void invalidate_attn_xn_cache() {}
void flush_pending_moe_combine() {}
'''


WRAPPERS = r'''
// The codecs are observed at their address/stream boundary, not emulated.
void store(Cache c, const float* k, const float* v, int width, int64_t p, int n, const long long* at, void*) {
    demand(width == Width, "single-slot KV width is not the vector width");
    submit([=] {
        for (int j = 0; j < n; ++j) encode(c.k, c.ks, c.v, c.vs, k, v, j, (at ? *at : p) + j);
    });
}

void native_store(Qwen4* e, Qwen4::Block& b, int64_t p, int n, bool projected) {
    if (!projected) e->lin_pair(b.wk, b.wv, e->xn_, e->kraw_, e->v_, n, e->xq_);
    const auto* at = e->recording_ ? e->at_ : nullptr;
    head_norm_rope(e->kraw_, e->head_dim_, nullptr, e->k_, e->head_dim_, e->n_kv_, e->n_rot_,
                   1.f, e->turn(p), n, 0.f, e->st_, nullptr, nullptr, 1, at ? at + 1 : nullptr);
    store({b.k_codes, b.k_scales, b.v_codes, b.v_scales}, e->k_, e->v_, Width, p, n, at, e->st_);
}
'''


ADAPTERS = r'''
void Qwen4::attn_store(Block& b, int64_t p, int n) {
    if (original_q4store) q4store(this, b, p, n, false);
    else native_store(this, b, p, n, false);
}
void Qwen4::block_rows(int64_t p, int n) {
    demand(n == 1, "unexpected upstream draft fixture shape");
    auto& b = blocks_[n_layer_];
    if (b.idx_block > 0) {
        demand(!recording_, "legacy fallback lost block rotary axes");
        b.idx_raw_ring[p] = xn_[0];
        if (p % b.idx_block == b.idx_block - 1) b.idx_pool[p / b.idx_block] = float(turn(p - b.idx_block + 1));
    }
    attn_store(b, p, n);
}
void legacy_draft_rows(Qwen4* e, const int32_t* tokens, int first, int n) {
    ++legacy;
    demand(first == 1 && n == 2, "unexpected legacy arguments");
    e->xn_[0] = float(tokens[first]) + e->hn_[Hidden];
    e->block_rows(e->pos_ + first, 1);
    copy2(e->hn_ + 2 * Hidden, e->hn_, Hidden, nullptr, nullptr, 0, e->st_);
}
void (*original_q4_draft_rows)(Qwen4*, const int32_t*, int, int) = legacy_draft_rows;
'''


WITNESS = r'''
constexpr std::array<int, 4> selected{5, 2, 7, 3};
constexpr std::array<int32_t, 4> tokens{11, 12, 13, 14};
constexpr int home = 1;
void init(Qwen4& e) {
    original_q4store = native_store;
    for (auto& s : e.slot) for (auto& t : s.kv) tapes.emplace(t.k.data(), &t);
}
struct Expected { int seq, pos, turn, token, index_turn; };

void check_tapes(const Qwen4& e, const std::vector<Expected>& expected, int layer = 1) {
    for (int s = 0; s < Seqs; ++s) {
        const auto& t = e.slot[s].kv[layer];
        demand(t.writes[0] == 0 && t.k[0] == Untouched && t.v[0] == Untouched &&
               t.ks[0] == NoScale && t.vs[0] == NoScale, "committed KV row 0 changed");
        for (int p = 1; p < Room; ++p) {
            const auto want = std::find_if(expected.begin(), expected.end(), [=](const auto& x) {
                return x.seq == s && x.pos == p;
            });
            if (want == expected.end()) {
                demand(t.writes[p] == 0 && t.k[p] == Untouched && t.v[p] == Untouched &&
                       t.ks[p] == NoScale && t.vs[p] == NoScale, "foreign KV row modified");
                continue;
            }
            const int signal = want->token + s * 10 + 1;
            demand(t.writes[p] == 1 && t.k[p] == signal && t.v[p] == signal + 1,
                   "accepted KV row missing, duplicated, or read the wrong token/hn");
            demand(t.ks[p] == want->turn && t.vs[p] == want->turn + 200, "wrong turn for accepted KV row");
        }
        for (int p = 0; p < Room; ++p) {
            int raw = NoIndex, pool = NoIndex;
            const int block = e.blocks_[layer].idx_block;
            if (block) for (const auto& x : expected) if (x.seq == s) {
                if (x.pos == p) raw = x.token + s * 10 + 1;
                if (x.pos % block == block - 1 && x.pos / block == p) pool = x.index_turn;
            }
            demand(e.slot[s].raw[p] == raw && e.slot[s].pool[p] == pool, "wrong IDX destination or pool turn");
        }
    }
}

void check_hn(const Qwen4& e, int count, bool deferred) {
    for (int s = 0; s < Seqs; ++s) {
        bool copied = !deferred && std::find(selected.begin(), selected.begin() + count, s) != selected.begin() + count;
        const auto& h = e.slot[s].hn;
        for (int j = 0; j < Hidden; ++j) {
            demand(h[j] == s * 10 + (copied ? 2 : 0), "wrong hn[0] materialization");
            demand(h[j + Hidden] == s * 10 + 1 && h[j + 2 * Hidden] == s * 10 + 2, "write into source hn slab");
        }
    }
}
void check_restored(const Qwen4& e) {
    demand(e.bound() == home && !e.rows_of_ && e.n_rows_of_ == 0 && !e.recording_ && !e.whole_rec_ && !capture,
           "DRWB did not restore host ownership");
}

using Batch = bool (*)(Qwen4*, const int*, const int32_t*, int, bool);
void single(Batch batch, const std::string& path, const std::string& format, bool deferred) {
    Qwen4 e;
    init(e);
    if (format == "native") e.opt_.kv_format = KvFmt::native;
    if (format == "turbo4") layout = KvLayout::turbo4k3v;
    if (format == "unmounted") original_q4store = nullptr;
    e.opt_.graphs = path != "opt-off";
    if (path == "begin") fault = Fault::begin;
    if (path == "end") fault = Fault::end;
    if (path == "instantiate") fault = Fault::instantiate;
    if (path == "launch") fault = Fault::launch;
    const int s = selected[0];
    e.slot[s].pos = 36;
    e.slot[s].images = {{1, 24, 6}};  // 24 patches, span 6: turns are 18 less than positions.
    e.blocks_[1].idx_block = 4;
    demand(batch(&e, selected.data(), tokens.data(), 1, deferred), "single commit wrongly refused");
    std::vector<Expected> want{{s, 37, 19, tokens[0], NoIndex}};
    check_tapes(e, want);
    check_hn(e, 1, deferred);
    check_restored(e);
    if (path == "replay") {
        e.slot[s].pos = 62;
        e.slot[s].images = {{2, 16, 4}};  // New position AND offset; the graph key remains the same.
        const int32_t changed = tokens[0] + 8;
        demand(batch(&e, selected.data(), &changed, 1, deferred), "cached single commit refused");
        want.push_back({s, 63, 51, changed, 48});
        check_tapes(e, want);
        check_hn(e, 1, deferred);
        check_restored(e);
        demand(begins == 1 && executions == 2 && h2d == 4, "replay did not use the captured device addresses");
    } else {
        const int attempts = (path == "default" || path == "env-off" || path == "opt-off") ? 0 : 1;
        demand(begins == attempts && executions == 0 && h2d == 2, "wrong direct/capture transition");
    }
}

void multi(Batch batch, int count, bool deferred) {
    Qwen4 e;
    init(e);
    e.main_hot = true;  // Only the main layer has a hot arena; blk.40 must still batch.
    e.blocks_[1].idx_block = 4;
    std::vector<Expected> want;
    for (int j = 0; j < count; ++j) {
        const int s = selected[j];
        const int pos = 39 + 8 * j;
        e.slot[s].pos = pos - 1;
        e.slot[s].images = {{1, 2 * (j + 2), 2}};
        const int turn = pos - j - 2;
        want.push_back({s, pos, turn, tokens[j], turn - 3});
    }
    demand(batch(&e, selected.data(), tokens.data(), count, deferred), "eligible multi-slot commit was refused");
    check_tapes(e, want);
    check_restored(e);
    check_hn(e, count, deferred);
    demand(!hot.sync && !hot.fill && !hot.mark, "blk.40 commit used the main hot tail");
}

void refused(Batch batch, const std::string& cause) {
    Qwen4 e;
    init(e);
    if (cause == "native") e.opt_.kv_format = KvFmt::native;
    if (cause == "turbo4") layout = KvLayout::turbo4k3v;
    if (cause == "noat") e.at_ = nullptr;
    if (cause == "unmounted") original_q4store = nullptr;
    const int rows = cause == "oversize" ? 5 : 2;
    demand(!batch(&e, selected.data(), tokens.data(), rows, false), "unsafe DRWB accepted");
    demand(e.holds == 0 && e.covers == 0 && h2d == 0 && legacy == 0, "refusal left side effects before fallback");
    check_restored(e);
    check_tapes(e, {});
    check_hn(e, 0, true);
    if (rows != 2) return;
    std::vector<Expected> want;
    for (int j = 0; j < rows; ++j) {
        const int s = selected[j];
        const int32_t pair[2]{3, tokens[j]};
        e.hold(s);
        musa_q4_draft_rows(&e, pair, 1, 2);
        want.push_back({s, int(e.slot[s].pos) + 1, int(e.slot[s].pos) + 1, tokens[j], NoIndex});
    }
    e.hold(home);
    demand(legacy == rows && h2d == 0, "per-slot legacy write did not run exactly once");
    check_tapes(e, want);
    check_hn(e, rows, false);
}

using DraftRows = void (*)(Qwen4*, const int32_t*, int, int);
void axes(Batch batch, const std::string& which, DraftRows fallback = musa_q4_draft_rows) {
    Qwen4 e;
    init(e);
    if (which == "later-slot") {
        e.slot[selected[1]].pos = 6;
        e.slot[selected[1]].images = {{4, 3, 2}};
        e.blocks_[1].idx_block = 4;
        demand(!batch(&e, selected.data(), tokens.data(), 2, true), "partially eligible batch was committed");
        demand(e.covers <= 1 && h2d == 0 && begins == 0, "later image refusal staged work");
        check_tapes(e, {});
        check_hn(e, 0, true);
        check_restored(e);
        return;
    }
    const int s = selected[0];
    const int pos = which == "late" ? 11 : (which == "inside" ? 6 : 7);
    const int block = which == "unindexed" ? 0 : 4;
    const bool has_image = which != "text";
    const bool admit = which != "crosses" && which != "inside";
    e.slot[s].pos = pos - 1;
    if (has_image) e.slot[s].images = {{4, 3, 2}};
    e.blocks_[1].idx_block = block;
    const int64_t logical_turn = has_image ? pos - 1 : pos;
    demand(batch(&e, selected.data(), tokens.data(), 1, false) == admit,
           "wrong graph admission at an image/index boundary");
    check_restored(e);
    if (!admit) {
        demand(e.covers == 0 && h2d == 0 && begins == 0, "image refusal staged work");
        check_tapes(e, {});
        if (which == "inside") return;
        const int32_t pair[2]{3, tokens[0]};
        e.hold(s);
        fallback(&e, pair, 1, 2);
        e.hold(home);
        demand(legacy == 1 && begins == 0 && h2d == 0, "per-slot fallback lost picture axes");
        check_tapes(e, {{s, 7, 6, tokens[0], 4}});
    } else {
        check_tapes(e, {{s, pos, int(logical_turn), tokens[0], int(logical_turn) - 3}});
    }
}

// Driver handles can be recycled immediately, even for an unrelated pass.
void graph_owners() {
    Engine e, peer;
    int sum = 0;
    auto run = [&](Engine& eng, int key) {
        const int before = sum;
        sym_pp_exec_graph(&eng, {key}, true, [&] { submit([&, key] { sum += key; }); });
        demand(sum == before + key, "wrong, missing, or repeated graph output");
    };
    run(e, 1);
    auto* a = static_cast<Program*>(e.step_passes_.at({1}));
    // External drop_recordings leaves the key but not its recording.
    e.step_passes_.at({1}) = nullptr;
    e.graphs_.clear();
    e.rec_made_.clear();
    cudaGraphExecDestroy(a);
    run(e, 2);
    demand(e.step_passes_.at({2}) == a, "driver did not reuse graph handle");
    run(peer, 2);
    run(e, 3);
    demand(destroys[a] == 1 && e.graphs_.size() == 2, "stale entry consumed another pass's budget");
    const int recorded = begins;
    run(e, 2);
    run(e, 4);
    run(e, 2);
    run(peer, 2);
    demand(begins == recorded + 1 && !e.step_passes_.at({3}), "eviction did not preserve MRU and peer");
    fault = Fault::launch;
    run(e, 2);
    demand(!e.step_passes_.at({2}) && e.graphs_.size() == 1 && !e.rec_made_.count(a), "failed replay retained");
    run(e, 5);
    demand(!e.step_passes_.at({5}) && e.graphs_.size() == 1 && e.rec_made_.size() == 1, "failed first launch retained");
    fault = Fault::none;
    run(e, 5);
    run(e, 4);
    demand(begins == recorded + 3 && e.graphs_.size() == 2, "recovery lost a live pass");
}

void hot_main() {
    Qwen4 e;
    init(e);
    e.main_hot = true;
    Engine::Row rows[2]{{home, 31, nullptr}, {home, 32, nullptr}};
    e.rows_of_ = rows;
    e.n_rows_of_ = 2;
    e.xn_[0] = 24;
    e.xn_[Emb] = 25;
    e.attn_store(e.blocks_[0], 31, 2);
    demand(hot.sync == 1 && hot.fill == 1 && hot.mark == 1, "main hot tail lost its synchronization path");
    const auto& t = e.slot[home].kv[0];
    demand(t.writes[31] == 1 && t.writes[32] == 1, "main hot tail wrote the wrong rows");
}

void ready() {
    Qwen4 e;
    init(e);
    const Engine* engine = &e;
    Engine other;
    demand(@READY@ && @READY@(engine, 2), "linked SAW4 draft store not available");
    demand(!@READY@(engine, 0) && !@READY@(engine, 1) &&
           !@READY@(engine, RowCaches::kMax + 1) && !@READY@(&other, 2),
           "provider accepted an unsupported topology");
}

int main(int argc, char** argv) {
    try {
        const std::string mode = argv[1];
        if (mode == "single") single(sym_pp_draft_rows_batch, argv[2], argv[3], std::atoi(argv[4]) != 0);
        else if (mode == "multi") multi(sym_pp_draft_rows_batch, std::atoi(argv[2]), std::atoi(argv[3]) != 0);
        else if (mode == "refused") refused(sym_pp_draft_rows_batch, argv[2]);
        else if (mode == "axes") axes(sym_pp_draft_rows_batch, argv[2]);
        else if (mode == "hot") hot_main();
        else if (mode == "owners") graph_owners();
        else if (mode == "ready") ready();
        @RUN_MUTANTS@
        else return 2;
        (void)argc;
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
'''


def make_program():
    parser = runpy.run_path(str(PARSER))
    extract = parser["extract_named_block"]
    strip = parser["strip_cpp_comments"]
    moe, tq, q4 = (strip(p.read_text(encoding="utf-8")) for p in (MOE, TQ, Q4))

    def fn(source, name, optional=False):
        setup = extract(source, rf"^[ \t]*(?:template <class Fn>\s+)?[^\n;{{}}]+\b{re.escape(name)}\s*\(")
        if setup is None:
            if optional:
                return ""
            raise AssertionError(f"production definition missing: {name}")
        return "".join(setup)

    def struct(source, name):
        return "".join(extract(source, rf"^struct {name}\b")) + ";"

    batch = fn(moe, "sym_pp_draft_rows_batch")
    draft = fn(moe, "musa_q4_draft_rows")
    variants = {
        "zero-pos": (r"attn_store\(B, pos1_arr\[0\], m\)", "attn_store(B, 0, m)",
                     'single(mut_zero_pos, "default", "saw", false)'),
        "no-preflight": (rf"if\s*\(\s*m\s*>\s*1\s*&&\s*\(\s*!{READY}\s*\|\|[^;{{}}]+\{{\s*return false;\s*\}}",
                         "", 'refused(mut_no_preflight, "native")'),
        "ignore-axes": (rf"\s*\|\|\s*{AXES}\(e, p1\)", "", 'axes(mut_ignore_axes, "crosses")'),
    }
    mutations, dispatch = [], []
    for mode, (pattern, replacement, call) in variants.items():
        text, changes = re.subn(pattern, replacement, batch, count=1)
        if changes:
            mutations.append(text.replace("sym_pp_draft_rows_batch", "mut_" + mode.replace("-", "_"), 1))
            dispatch.append(f'else if (mode == "{mode}") {call};')
    draft_mutant, changes = re.subn(rf"\s*\|\|\s*{AXES}\(e, pos\)", "", draft, count=1)
    if changes:
        mutations.append(draft_mutant.replace("musa_q4_draft_rows", "mut_legacy_axes", 1))
        dispatch.append('else if (mode == "legacy-axes") axes(sym_pp_draft_rows_batch, "crosses", mut_legacy_axes);')
    original = re.search(r"(?m)^void \(\*original_q4store\)[^\n]+;", tq)
    if not original:
        raise AssertionError("production store fallback symbol missing")

    return "\n".join((
        HOST, struct(tq, "Cache"), fn(tq, "saw"), fn(tq, "q4compressed"), fn(tq, "q4cache"),
        fn(q4, "Qwen4::turn_of"), fn(q4, "Qwen4::turn"), WRAPPERS, original[0],
        fn(tq, "q4_saw4_store_rows_ready", optional=True), fn(tq, "q4store"),
        f'extern "C" __attribute__((weak)) bool {READY}(const void*, int) noexcept;',
        "#ifndef NO_PROVIDER", fn(tq, READY, optional=True), "#endif",
        struct(moe, "SymGraphLruSlot"), struct(moe, "SymPpTelemetry"), ADAPTERS,
        *(fn(moe, name) for name in ("sym_pp_tel", "sym_pp_graph_cap", "sym_pp_graph_min_free_bytes",
                                    "sym_graph_lru", "sym_graph_retire", "sym_pp_exec_graph",
                                    "musa_draft_rows_graph_enabled")),
        struct(moe, "MusaDraftRowsHrRing"), fn(moe, "draft_rows_hr_ring"),
        fn(moe, AXES, optional=True), draft, batch, *mutations,
        WITNESS.replace("@READY@", READY).replace("@RUN_MUTANTS@", "\n".join(dispatch)),
    ))


class DraftStorePositionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        work = pathlib.Path(tmp.name)
        cls.program = make_program()
        cls.normal = cls.build(work / "drwb", [])
        cls.no_provider = cls.build(work / "drwb-unlinked", ["-DNO_PROVIDER"])

    @classmethod
    def build(cls, binary, flags):
        result = subprocess.run(
            [os.environ.get("CXX", "c++"), "-std=c++17", "-Werror", "-O1", *flags,
             "-x", "c++", "-", "-o", str(binary)],
            input=cls.program, capture_output=True, text=True, timeout=20,
        )
        if result.returncode:
            raise AssertionError(result.stderr)
        return binary

    def check(self, *args, graph=None, failure=None, unlinked=False):
        env = os.environ.copy()
        for name in ("HERD_MUSA_DRAFT_ROWS_GRAPH", "HERD_MUSA_BATCHED_DRAFT_ROWS", "HERD_DEBUG",
                     "HERD_MUSA_SYM_GRAPH_CAP", "HERD_MUSA_GRAPH_MIN_FREE_MIB", "HERD_MUSA_AUDIT_LMEM"):
            env.pop(name, None)
        if graph is not None:
            env["HERD_MUSA_DRAFT_ROWS_GRAPH"] = graph
        if args[0] == "owners":
            env["HERD_MUSA_SYM_GRAPH_CAP"] = "2"
        rc = subprocess.run([self.no_provider if unlinked else self.normal, *map(str, args)],
                            capture_output=True, env=env, text=True, timeout=5)
        self.assertEqual(rc.returncode, int(failure is not None), rc.stderr)
        if failure is not None:
            self.assertIn(failure, rc.stderr)

    def test_graph_recycling_keeps_current_key_and_other_engine_alive(self):
        self.check("owners")

    def test_single_accepts_only_the_live_position_and_rope_turn(self):
        for path, graph in (("default", None), ("env-off", "0"), ("opt-off", "1"), ("begin", "1"),
                            ("end", "1"), ("instantiate", "1"), ("launch", "1"), ("replay", "1")):
            for fmt, deferred in (("saw", 0), ("native", 1), ("unmounted", 0), ("turbo4", 1)):
                with self.subTest(path=path, fmt=fmt, deferred=deferred):
                    self.check("single", path, fmt, deferred, graph=graph)
        self.check("single", "default", "unmounted", 1, unlinked=True)

    def test_multi_commit_keeps_each_slots_own_kv_idx_and_hn(self):
        for rows, deferred in ((2, 0), (2, 1), (4, 0), (4, 1)):
            with self.subTest(rows=rows, deferred=deferred):
                self.check("multi", rows, deferred)
        self.check("multi", 4, 1, graph="1")
        self.check("hot")

    def test_unsupported_multi_commit_has_no_side_effects_before_legacy(self):
        for reason in ("native", "turbo4", "unmounted", "noat", "oversize", "unlinked"):
            with self.subTest(reason=reason):
                self.check("refused", reason, unlinked=reason == "unlinked")
        self.check("ready")

    def test_index_pool_overlapping_a_picture_uses_upstream_axes(self):
        for case in ("crosses", "inside", "late", "unindexed", "text", "later-slot"):
            with self.subTest(case=case):
                self.check("axes", case, graph="1")

    def test_position_preflight_and_axes_mutants_are_rejected(self):
        for mode, error in (("zero-pos", "committed KV row 0 changed"),
                            ("no-preflight", "unsafe DRWB accepted"),
                            ("ignore-axes", "wrong graph admission at an image/index boundary"),
                            ("legacy-axes", "legacy fallback lost block rotary axes")):
            with self.subTest(mode=mode):
                self.check(mode, graph="1" if mode.endswith("-axes") else None, failure=error)


if __name__ == "__main__":
    unittest.main()
