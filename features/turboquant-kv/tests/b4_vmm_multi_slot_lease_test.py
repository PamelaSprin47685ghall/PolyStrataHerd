#!/usr/bin/env python3
"""Adversarial Constrained Combinatorial Testing (CCT) contract & C++17 host-mock
verification suite for generalizing features/turboquant-kv/include/b1_vmm_lease.hpp
from --batch 1 to --batch >= 1 (4-stream shared 2M KV, Qwen4).

Compiles and executes the REAL features/turboquant-kv/include/b1_vmm_lease.hpp
against a thin, memory-trapping C++17 Engine/CUDA mock shim (no re-implementation
of lease logic in Python), plus static caller invariant checks.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
LEASE_HPP = REPO_ROOT / "features" / "turboquant-kv" / "include" / "b1_vmm_lease.hpp"
SEAMS_CUDA_CPP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "seams_cuda.cpp"
SEAMS_HIP_CPP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "seams.cpp"
QWEN4_HIP_CPP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "qwen4_hip.cpp"

MOCK_ENV_HPP = r"""#pragma once
namespace herd {
inline bool seam_trace_enabled() noexcept { return false; }
}
"""

MOCK_RUNTIME_HPP = r"""#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>

using cudaError_t = int;
using cudaStream_t = void*;
constexpr cudaError_t cudaSuccess = 0;
constexpr int cudaMemcpyDeviceToDevice = 3;

namespace mock_rt {

struct SlabInfo {
    uint8_t* base = nullptr;
    size_t cap_bytes = 0;
    size_t mapped_bytes = 0;
    bool is_kv = false;
    int seq_hint = -1;
};

inline std::unordered_map<void*, SlabInfo>& slabs() {
    static std::unordered_map<void*, SlabInfo> s;
    return s;
}

inline int& current_device() {
    static int d = 0;
    return d;
}

inline int& sync_count() {
    static int c = 0;
    return c;
}

inline void register_slab(void* p, size_t cap_bytes, bool is_kv, int seq_hint) {
    slabs()[p] = SlabInfo{static_cast<uint8_t*>(p), cap_bytes, is_kv ? 0 : cap_bytes, is_kv, seq_hint};
}

inline void set_mapped(void* p, size_t mapped_bytes) {
    auto it = slabs().find(p);
    if (it == slabs().end()) throw std::runtime_error("mock_rt: unknown slab in set_mapped");
    if (mapped_bytes > it->second.cap_bytes) throw std::runtime_error("mock_rt: mapped > cap");
    it->second.mapped_bytes = mapped_bytes;
}

inline void check_access(const void* p, size_t nbytes, const char* role) {
    if (nbytes == 0) return;
    auto it = slabs().find(const_cast<void*>(p));
    if (it == slabs().end()) {
        throw std::runtime_error(std::string("mock_rt: ") + role + " pointer not registered");
    }
    if (nbytes > it->second.mapped_bytes) {
        throw std::runtime_error(
            std::string("mock_rt: ") + role + " access exceeds mapped bytes (" +
            std::to_string(nbytes) + " > " + std::to_string(it->second.mapped_bytes) + ")");
    }
}

}  // namespace mock_rt

inline cudaError_t cudaGetDevice(int* dev) {
    if (dev) *dev = mock_rt::current_device();
    return cudaSuccess;
}

inline cudaError_t cudaSetDevice(int dev) {
    mock_rt::current_device() = dev;
    return cudaSuccess;
}

inline cudaError_t cudaStreamSynchronize(cudaStream_t) {
    ++mock_rt::sync_count();
    return cudaSuccess;
}

inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, int, cudaStream_t) {
    mock_rt::check_access(src, count, "src");
    mock_rt::check_access(dst, count, "dst");
    if (count > 0 && dst != src) std::memcpy(dst, src, count);
    return cudaSuccess;
}

namespace strata::poly {
inline void ck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) throw std::runtime_error(std::string("ck failed: ") + what);
}
inline cudaStream_t cs(void* st) { return st; }
}  // namespace strata::poly
"""

MOCK_ENGINE_HPP = r"""#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>
#include <runtime.hpp>

namespace strata::poly {

struct Engine {
    struct Options {
        int batch = 1;
        bool kv_grow = true;
        int64_t max_context = 4096;
    };
    struct Kv {
        void* p = nullptr;
        size_t mapped = 0;
        size_t bytes = 0;  // bytes per `per` rows
        int per = 1;
    };
    struct Buf {
        void* p = nullptr;
        size_t bytes = 0;  // for per>0: bytes per `per` rows; for per==0: total bytes
        int per = 0;
    };
    struct Image {};
    struct Seq {
        int64_t pos = 0;
        int64_t kv_rows = 0;
        int64_t kv_reach = 0;
        int64_t ahead_pos = -1;
        float* state = nullptr;
        std::vector<Kv> kv;
        std::vector<Buf> bufs;
        std::vector<Image> images;
    };

    Options opt_;
    bool vmm_ = true;
    bool pool_on_ = false;
    int device_ = 0;
    void* st_ = reinterpret_cast<void*>(0x1);
    int bound_ = 0;
    int win_ = 0;
    int64_t pos_ = 0;
    int64_t kv_rows_ = 0;
    int64_t kv_reach_ = 0;
    int64_t ahead_pos_ = -1;
    float* state_ = nullptr;
    size_t state_n_ = 0;
    std::vector<Kv> kv_;
    std::vector<Buf> bufs_;
    std::vector<Image> images_;
    uint64_t images_set_ = 0;
    std::vector<Seq> seqs_;
    std::unique_ptr<Engine> next_;

    uint64_t rec_call_ = 0;
    size_t again_ = SIZE_MAX;

    // Instrumentation for adversarial checks
    int drop_recordings_calls = 0;
    int trim_step_graphs_calls = 0;
    int clear_arch_graphs_calls = 0;
    int alloc_caches_calls = 0;
    int on_copy_seq_calls = 0;
    int vmm_unmap_calls = 0;
    int cover_calls = 0;
    size_t peak_mapped_bytes = 0;
    std::function<void(Engine*, int64_t)> on_cover_hook;
    std::vector<std::unique_ptr<uint8_t[]>> owned_mem_;

    virtual ~Engine() = default;

    int sequences() const noexcept { return static_cast<int>(seqs_.size()); }

    void park_bound() {
        auto& s = seqs_[size_t(bound_)];
        s.pos = pos_;
        s.kv_rows = kv_rows_;
        s.kv_reach = kv_reach_;
        s.ahead_pos = ahead_pos_;
        s.state = state_;
        s.kv = std::move(kv_);
        s.bufs = std::move(bufs_);
        s.images = std::move(images_);
    }

    void take_bound(int idx) {
        bound_ = idx;
        auto& s = seqs_[size_t(bound_)];
        pos_ = s.pos;
        kv_rows_ = s.kv_rows;
        kv_reach_ = s.kv_reach;
        ahead_pos_ = s.ahead_pos;
        state_ = s.state;
        kv_ = std::move(s.kv);
        bufs_ = std::move(s.bufs);
        images_ = std::move(s.images);
    }

    void hold(int s) {
        if (s < 0 || s >= sequences()) throw std::out_of_range("hold: bad seq");
        if (s == bound_) return;
        park_bound();
        take_bound(s);
    }

    void drop_recordings() { ++drop_recordings_calls; }
    void trim_step_graphs(int, bool) { ++trim_step_graphs_calls; }
    void clear_arch_graphs() { ++clear_arch_graphs_calls; }
    void alloc_caches() { ++alloc_caches_calls; }
    void on_copy_seq(int, int) { ++on_copy_seq_calls; }

    size_t total_mapped_bytes() const {
        size_t tot = 0;
        for (const auto& k : kv_) tot += k.mapped;
        for (int s = 0; s < sequences(); ++s) {
            if (s == bound_) continue;
            for (const auto& k : seqs_[size_t(s)].kv) tot += k.mapped;
        }
        return tot;
    }

    size_t seq_mapped_bytes(int s) const {
        size_t tot = 0;
        const auto& kv = (s == bound_) ? kv_ : seqs_[size_t(s)].kv;
        for (const auto& k : kv) tot += k.mapped;
        return tot;
    }

    int64_t seq_kv_rows(int s) const {
        return (s == bound_) ? kv_rows_ : seqs_[size_t(s)].kv_rows;
    }

    void record_peak() {
        peak_mapped_bytes = std::max(peak_mapped_bytes, total_mapped_bytes());
    }

    void vmm_unmap(Kv& k, size_t keep_bytes) {
        ++vmm_unmap_calls;
        if (keep_bytes > k.mapped) throw std::logic_error("vmm_unmap: keep > mapped");
        k.mapped = keep_bytes;
        mock_rt::set_mapped(k.p, keep_bytes);
    }

    void cover(int64_t end) {
        ++cover_calls;
        if (on_cover_hook) on_cover_hook(this, end);
        if (end <= kv_rows_) {
            kv_reach_ = std::max(kv_reach_, end);
            return;
        }
        for (auto& k : kv_) {
            size_t blocks = (size_t(end) + size_t(k.per) - 1) / size_t(k.per);
            size_t need = blocks * k.bytes;
            if (need > k.mapped) {
                k.mapped = need;
                mock_rt::set_mapped(k.p, need);
            }
        }
        kv_rows_ = end;
        kv_reach_ = std::max(kv_reach_, end);
        record_peak();
    }

    uint8_t* alloc_backing(size_t cap_bytes, bool is_kv, int seq_hint) {
        owned_mem_.push_back(std::make_unique<uint8_t[]>(cap_bytes));
        uint8_t* p = owned_mem_.back().get();
        std::memset(p, 0, cap_bytes);
        mock_rt::register_slab(p, cap_bytes, is_kv, seq_hint);
        return p;
    }

    // Initialize `batch + 1` sequences with:
    //   buf[0]: KV saw4k4v (per=1, bytes=16 per row)
    //   buf[1]: KV QSA idx_pool (per=4, bytes=32 per 4 rows) -- tests per > 1!
    //   buf[2]: seq_alloc idx_raw_ring (per=0, bytes=64)
    //   state_: 16 floats
    void init_mock(int batch, int64_t max_ctx = 2048, int dev = 0) {
        opt_.batch = batch;
        opt_.kv_grow = true;
        opt_.max_context = max_ctx;
        vmm_ = true;
        pool_on_ = false;
        device_ = dev;
        state_n_ = 16;
        seqs_.clear();
        seqs_.resize(size_t(batch + 1));

        for (int s = 0; s <= batch; ++s) {
            auto& sq = seqs_[size_t(s)];
            sq.pos = 0;
            sq.kv_rows = 0;
            sq.kv_reach = 0;
            sq.ahead_pos = -1;

            // buf 0: per=1, 16 bytes/row
            uint8_t* kv0 = alloc_backing(size_t(max_ctx) * 16, true, s);
            // buf 1: per=4, 32 bytes/4 rows
            uint8_t* kv1 = alloc_backing(size_t((max_ctx + 3) / 4) * 32, true, s);
            // buf 2: per=0, 64 bytes
            uint8_t* ring = alloc_backing(64, false, s);
            // state: 16 floats
            uint8_t* st = alloc_backing(state_n_ * sizeof(float), false, s);

            sq.kv = {
                Kv{kv0, 0, 16, 1},
                Kv{kv1, 0, 32, 4},
            };
            sq.bufs = {
                Buf{kv0, 16, 1},
                Buf{kv1, 32, 4},
                Buf{ring, 64, 0},
            };
            sq.state = reinterpret_cast<float*>(st);
        }
        bound_ = 0;
        take_bound(0);
    }
};

}  // namespace strata::poly
"""

MOCK_QWEN4_HPP = r"""#pragma once
#include <engine.hpp>
namespace strata::poly {
struct Qwen4 : public Engine {};
}
"""

MOCK_QWEN35_HPP = r"""#pragma once
#include <engine.hpp>
namespace strata::poly {
struct Qwen35 : public Engine {};
}
"""

HARNESS_CPP = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <b1_vmm_lease.hpp>

using strata::poly::Engine;
using strata::poly::Qwen4;
using strata::poly::Qwen35;
namespace b1_vmm = herd::turbo_kv::b1_vmm;

static void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        std::exit(1);
    }
}

static size_t bytes_for_rows(int64_t rows) {
    // buf0: per=1, bytes=16; buf1: per=4, bytes=32
    return size_t(rows) * 16 + size_t((rows + 3) / 4) * 32;
}

static void fill_seq_pattern(Engine* e, int seq, int64_t rows, uint8_t tag) {
    const int home = e->bound_;
    e->hold(seq);
    e->cover(rows);
    e->pos_ = rows;
    // Fill buf0 (per=1, 16 B/row)
    uint8_t* p0 = static_cast<uint8_t*>(e->bufs_[0].p);
    for (int64_t r = 0; r < rows; ++r) {
        for (int j = 0; j < 16; ++j) {
            p0[r * 16 + j] = uint8_t((tag * 37 + r * 13 + j) & 0xFF);
        }
    }
    // Fill buf1 (per=4, 32 B/block)
    uint8_t* p1 = static_cast<uint8_t*>(e->bufs_[1].p);
    const int64_t nb = (rows + 3) / 4;
    for (int64_t b = 0; b < nb; ++b) {
        for (int j = 0; j < 32; ++j) {
            p1[b * 32 + j] = uint8_t((tag * 53 + b * 17 + j) & 0xFF);
        }
    }
    // Fill buf2 (per=0, 64 B)
    uint8_t* p2 = static_cast<uint8_t*>(e->bufs_[2].p);
    for (int j = 0; j < 64; ++j) p2[j] = uint8_t((tag * 11 + j) & 0xFF);
    // Fill state_
    for (size_t j = 0; j < e->state_n_; ++j) e->state_[j] = float(tag) * 100.0f + float(j);
    e->hold(home);
}

static void verify_seq_kv_pattern(Engine* e, int seq, int64_t rows, uint8_t tag, const char* ctx) {
    const int home = e->bound_;
    e->hold(seq);
    check(e->kv_rows_ >= rows, std::string(ctx) + ": kv_rows < expected");
    const uint8_t* p0 = static_cast<const uint8_t*>(e->bufs_[0].p);
    for (int64_t r = 0; r < rows; ++r) {
        for (int j = 0; j < 16; ++j) {
            uint8_t exp = uint8_t((tag * 37 + r * 13 + j) & 0xFF);
            if (p0[r * 16 + j] != exp) {
                check(false, std::string(ctx) + ": buf0 mismatch at row " + std::to_string(r));
            }
        }
    }
    const uint8_t* p1 = static_cast<const uint8_t*>(e->bufs_[1].p);
    const int64_t nb = (rows + 3) / 4;
    for (int64_t b = 0; b < nb; ++b) {
        for (int j = 0; j < 32; ++j) {
            uint8_t exp = uint8_t((tag * 53 + b * 17 + j) & 0xFF);
            if (p1[b * 32 + j] != exp) {
                check(false, std::string(ctx) + ": buf1 (per=4) mismatch at blk " + std::to_string(b));
            }
        }
    }
    e->hold(home);
}

static void verify_seq_ring_and_state(Engine* e, int seq, uint8_t tag, const char* ctx) {
    const int home = e->bound_;
    e->hold(seq);
    const uint8_t* p2 = static_cast<const uint8_t*>(e->bufs_[2].p);
    for (int j = 0; j < 64; ++j) {
        uint8_t exp = uint8_t((tag * 11 + j) & 0xFF);
        check(p2[j] == exp, std::string(ctx) + ": per=0 ring mismatch");
    }
    for (size_t j = 0; j < e->state_n_; ++j) {
        check(e->state_[j] == float(tag) * 100.0f + float(j), std::string(ctx) + ": state mismatch");
    }
    e->hold(home);
}

// =========================================================================
// T1: batch == 1 backward compatibility (Qwen4 & Qwen35)
// =========================================================================
static void test_batch1_compat() {
    Qwen4 q4;
    q4.init_mock(/*batch=*/1, 1024, 0);
    Qwen35 q35;
    q35.init_mock(/*batch=*/1, 1024, 0);

    check(b1_vmm::eligible(&q4), "T1: Qwen4 batch=1 must be eligible");
    check(b1_vmm::eligible(&q35), "T1: Qwen35 batch=1 must be eligible");

    q4.pool_on_ = true;
    check(!b1_vmm::eligible(&q4), "T1: pool_on_=true must disable lease");
    q4.pool_on_ = false;
    q4.vmm_ = false;
    check(!b1_vmm::eligible(&q4), "T1: vmm_=false must disable lease");
    q4.vmm_ = true;

    // copy_seq(0, 1)
    fill_seq_pattern(&q4, 0, 64, 1);
    int pre_swaps = 0, copied = 0;
    bool moved = b1_vmm::try_copy_seq_move(
        &q4, 0, 1,
        [&](Engine*, int, int64_t) { ++pre_swaps; },
        [&](Engine*) { ++copied; });
    check(moved && pre_swaps == 1 && copied == 1, "T1: copy_seq(0,1) must move");
    check(q4.seq_mapped_bytes(0) == 0, "T1: seq 0 must have 0 mapped bytes after move");
    check(q4.seq_mapped_bytes(1) == bytes_for_rows(64), "T1: seq 1 must hold 64 rows");
    verify_seq_kv_pattern(&q4, 1, 64, 1, "T1 after move");
    verify_seq_ring_and_state(&q4, 1, 1, "T1 after move");
    check(b1_vmm::save_source_seq(&q4, 0, 64) == 1, "T1: save_source_seq must return 1");

    // Repeat prompt on same slot (pos <= prefix_pos)
    q4.hold(0);
    q4.pos_ = 48;
    moved = b1_vmm::try_copy_seq_move(
        &q4, 0, 1,
        [&](Engine*, int, int64_t) { ++pre_swaps; },
        [&](Engine*) { ++copied; });
    check(moved && pre_swaps == 1, "T1: repeat copy_seq(0,1) must reuse seq 1 without re-swapping");

    // Repeat prompt exceeding prefix_pos throws
    q4.pos_ = 80;
    bool threw = false;
    try {
        b1_vmm::try_copy_seq_move(&q4, 0, 1, [](Engine*, int, int64_t) {}, [](Engine*) {});
    } catch (const std::logic_error&) {
        threw = true;
    }
    check(threw, "T1: copy_seq(0,1) pos > prefix_pos must throw");

    // copy_seq(1, 0) reverse swap
    q4.hold(1);
    q4.pos_ = 64;
    moved = b1_vmm::try_copy_seq_move(&q4, 1, 0, [](Engine*, int, int64_t) {}, [](Engine*) {});
    check(moved, "T1: reverse copy_seq(1,0) must move back");
    check(q4.seq_mapped_bytes(1) == 0, "T1: seq 1 must be 0 after reverse move");
    check(q4.seq_mapped_bytes(0) == bytes_for_rows(64), "T1: seq 0 must hold 64 rows after reverse");
    verify_seq_kv_pattern(&q4, 0, 64, 1, "T1 after reverse");

    // release_on_reset swaps 1 -> 0 back on batch==1
    moved = b1_vmm::try_copy_seq_move(&q4, 0, 1, [](Engine*, int, int64_t) {}, [](Engine*) {});
    check(moved, "T1: re-move 0->1");
    int reset_swaps = 0;
    b1_vmm::release_on_reset(&q4, [&](Engine*) { ++reset_swaps; });
    check(reset_swaps == 1, "T1: batch=1 release_on_reset must swap 1->0 and invoke callback");
    check(q4.seq_mapped_bytes(0) == bytes_for_rows(64) && q4.seq_mapped_bytes(1) == 0,
          "T1: batch=1 release_on_reset must reclaim slabs onto seq 0");

    // reclaim_on_cover on batch==1
    moved = b1_vmm::try_copy_seq_move(&q4, 0, 1, [](Engine*, int, int64_t) {}, [](Engine*) {});
    check(moved, "T1: re-move 0->1 for cover");
    q4.hold(0);
    q4.pos_ = 32;
    int cover_swaps = 0;
    bool rec = b1_vmm::reclaim_on_cover(&q4, [&](Engine*) { ++cover_swaps; });
    check(rec && cover_swaps == 1, "T1: batch=1 reclaim_on_cover must reclaim");
    check(q4.seq_mapped_bytes(0) == bytes_for_rows(64) && q4.seq_mapped_bytes(1) == 0,
          "T1: batch=1 reclaim_on_cover must return slabs to seq 0");

    b1_vmm::release_engine(&q4);
    b1_vmm::release_engine(&q35);
    std::printf("PASS T1: batch==1 backward compatibility\n");
}

// =========================================================================
// T2: batch == 4 model gating (Qwen4 eligible, Qwen35 excluded)
// =========================================================================
static void test_batch4_eligibility() {
    Qwen4 q4;
    q4.init_mock(/*batch=*/4, 2048, 0);
    Qwen35 q35;
    q35.init_mock(/*batch=*/4, 2048, 0);

    check(b1_vmm::eligible(&q4), "T2: Qwen4 batch=4 seqs=5 must be eligible");
    check(!b1_vmm::eligible(&q35), "T2: Qwen35 batch=4 must NOT be eligible");

    q4.pool_on_ = true;
    check(!b1_vmm::eligible(&q4), "T2: Qwen4 batch=4 pool_on_=true must NOT be eligible");
    q4.pool_on_ = false;

    q4.seqs_.pop_back();
    check(!b1_vmm::eligible(&q4), "T2: Qwen4 batch=4 with seqs_.size()!=5 must NOT be eligible");

    b1_vmm::release_engine(&q4);
    b1_vmm::release_engine(&q35);
    std::printf("PASS T2: batch==4 Qwen4 vs Qwen35 eligibility\n");
}

// =========================================================================
// T3: batch == 4 disjoint 4-stream admission (4x512 and asymmetric 1024+3x341)
// =========================================================================
static void run_disjoint_4stream(const int64_t lens[4], const char* label) {
    Qwen4 q4;
    q4.init_mock(/*batch=*/4, 2048, 0);
    // Attach a second PP=2 rank to verify multi-rank propagation too!
    q4.next_ = std::make_unique<Qwen4>();
    q4.next_->init_mock(/*batch=*/4, 2048, 1);

    // Wire on_cover_hook to mirror real seams_cuda.cpp cover() calling reclaim_on_cover
    auto wire_cover = [](Engine* eng) {
        eng->on_cover_hook = [](Engine* cur, int64_t) {
            b1_vmm::reclaim_on_cover(cur, [](Engine*) {});
        };
    };
    wire_cover(&q4);
    wire_cover(q4.next_.get());

    size_t expected_sum_bytes = 0;
    for (int slot = 0; slot < 4; ++slot) {
        const int dst = slot + 1;
        const uint8_t tag = uint8_t(10 + slot);

        // Prefill on seq 0 on both ranks
        fill_seq_pattern(&q4, 0, lens[slot], tag);
        fill_seq_pattern(q4.next_.get(), 0, lens[slot], uint8_t(tag + 50));
        expected_sum_bytes += bytes_for_rows(lens[slot]);

        // BGEN copy_seq(0, dst)
        bool moved = b1_vmm::try_copy_seq_move(
            &q4, 0, dst,
            [](Engine*, int, int64_t) {},
            [](Engine*) {});
        check(moved, std::string(label) + ": copy_seq(0," + std::to_string(dst) + ") must move");

        // After move: seq 0 MUST hold 0 mapped bytes on both ranks
        check(q4.seq_mapped_bytes(0) == 0, std::string(label) + ": rank0 seq0 must be 0 B");
        check(q4.next_->seq_mapped_bytes(0) == 0, std::string(label) + ": rank1 seq0 must be 0 B");

        // Peak mapped bytes across ALL 5 seqs MUST NOT exceed sum(slots 1..dst)
        check(q4.peak_mapped_bytes == expected_sum_bytes,
              std::string(label) + ": rank0 peak mapped exceeded sum of active slots (" +
              std::to_string(q4.peak_mapped_bytes) + " vs " + std::to_string(expected_sum_bytes) + ")");
        check(q4.next_->peak_mapped_bytes == expected_sum_bytes,
              std::string(label) + ": rank1 peak mapped exceeded sum of active slots");

        // Simulate BGEN reset() on seq 0 (bound_ == 0) with seams_cuda.cpp:3822-style callback
        q4.hold(0);
        q4.next_->hold(0);
        int reset_cb_calls = 0;
        b1_vmm::release_on_reset(&q4, [&](Engine* cur) {
            ++reset_cb_calls;
            // seams_cuda.cpp:3822 checks cur->bound_ == 1
            check(cur->bound_ != 0, std::string(label) + ": reset(0) on batch=4 must NOT invoke on_swapped");
        });
        check(reset_cb_calls == 0, std::string(label) + ": reset(0) on batch=4 must not fire on_swapped");
        q4.pos_ = 0;
        q4.next_->pos_ = 0;

        // Verify ALL previously admitted slots 1..dst are completely intact!
        for (int prev = 0; prev <= slot; ++prev) {
            verify_seq_kv_pattern(&q4, prev + 1, lens[prev], uint8_t(10 + prev), label);
            verify_seq_ring_and_state(&q4, prev + 1, uint8_t(10 + prev), label);
            verify_seq_kv_pattern(q4.next_.get(), prev + 1, lens[prev], uint8_t(60 + prev), label);
            verify_seq_ring_and_state(q4.next_.get(), prev + 1, uint8_t(60 + prev), label);
        }
    }

    // Validate 4-stream batch step
    int active[4] = {1, 2, 3, 4};
    b1_vmm::validate_batch_step(&q4, active, 4);

    // Also verify cover() on seq 0 with pos == 0 while lent_to >= 1 does NOT touch lent_to
    q4.hold(0);
    q4.pos_ = 0;
    // Re-admit slot 1 (overwriting finished slot 1!) to arm lent_to=1, then do cover(pos=0) without reset
    fill_seq_pattern(&q4, 0, 128, 99);
    bool ov = b1_vmm::try_copy_seq_move(&q4, 0, 1, [](Engine*, int, int64_t) {}, [](Engine*) {});
    check(ov, std::string(label) + ": overwrite finished slot 1 must move");
    check(q4.seq_mapped_bytes(1) == bytes_for_rows(128),
          std::string(label) + ": overwrite slot 1 must unmap old 512/1024 slab first");
    q4.hold(0);
    q4.pos_ = 0;
    int cover_cb = 0;
    bool rec0 = b1_vmm::reclaim_on_cover(&q4, [&](Engine*) { ++cover_cb; });
    check(!rec0 && cover_cb == 0,
          std::string(label) + ": cover(pos=0) on batch=4 must clear lease without swapping");
    verify_seq_kv_pattern(&q4, 1, 128, 99, "after cover(pos=0)");

    b1_vmm::release_engine(q4.next_.get());
    b1_vmm::release_engine(&q4);
    std::printf("PASS T3 (%s): 4-stream disjoint peak=%zu B == exact sum(slots 1..4)\n",
                label, expected_sum_bytes);
}

static void test_batch4_disjoint() {
    const int64_t sym[4] = {512, 512, 512, 512};
    run_disjoint_4stream(sym, "T3-sym-4x512");
    const int64_t asym[4] = {1024, 341, 341, 341};
    run_disjoint_4stream(asym, "T3-asym-1024+3x341");
}

// =========================================================================
// T4: batch == 4 shared-prefix cover() & load_state() on seq 0 while lent_to >= 1
// =========================================================================
static void test_batch4_shared_prefix_reclaim() {
    Qwen4 q4;
    q4.init_mock(/*batch=*/4, 1024, 0);

    // Wire cover() hook to catch infinite recursion if lease isn't cleared BEFORE cover()!
    int cover_reentry = 0;
    q4.on_cover_hook = [&](Engine* cur, int64_t) {
        ++cover_reentry;
        check(cover_reentry <= 2, "T4: infinite recursion in reclaim_on_cover -> cover()!");
        b1_vmm::reclaim_on_cover(cur, [](Engine*) {});
        --cover_reentry;
    };

    // Admit slot 2 with 64 rows -> lent_to == 2, seq 0 has 0 mapped bytes
    fill_seq_pattern(&q4, 0, 64, 21);
    check(b1_vmm::try_copy_seq_move(&q4, 0, 2, [](Engine*, int, int64_t) {}, [](Engine*) {}),
          "T4: move 0->2");
    check(q4.seq_mapped_bytes(0) == 0, "T4: seq 0 unmapped after 0->2");

    // Shared-prefix continuation on seq 0 with pos = 41 (non-multiple of per=4!)
    q4.hold(0);
    q4.pos_ = 41;
    int cb = 0;
    bool rec = b1_vmm::reclaim_on_cover(&q4, [&](Engine*) { ++cb; });
    check(rec && cb == 1, "T4: shared-prefix reclaim_on_cover must materialize seq 0");
    // Slot 2 MUST still hold its intact 64 rows (NOT stolen, NOT unmapped!)
    check(q4.seq_mapped_bytes(2) == bytes_for_rows(64), "T4: slot 2 must remain intact");
    verify_seq_kv_pattern(&q4, 2, 64, 21, "T4 slot 2 intact");
    // Seq 0 MUST hold exact [0, 41) copied from slot 2 (both per=1 and per=4 buffers!)
    check(q4.seq_kv_rows(0) >= 41, "T4: seq 0 kv_rows >= 41");
    verify_seq_kv_pattern(&q4, 0, 41, 21, "T4 seq 0 materialized prefix");

    // Now test reclaim_on_load_state while lent_to == 3
    q4.hold(0);
    q4.pos_ = 0;
    fill_seq_pattern(&q4, 0, 50, 33);
    check(b1_vmm::try_copy_seq_move(&q4, 0, 3, [](Engine*, int, int64_t) {}, [](Engine*) {}),
          "T4: move 0->3");
    check(q4.seq_mapped_bytes(0) == 0, "T4: seq 0 unmapped after 0->3");

    q4.hold(0);
    int load_cb = 0;
    b1_vmm::reclaim_on_load_state(&q4, 37, [&](Engine*) { ++load_cb; });
    check(load_cb == 1, "T4: reclaim_on_load_state(pos=37) must materialize seq 0");
    check(q4.seq_mapped_bytes(3) == bytes_for_rows(50), "T4: slot 3 must remain intact");
    verify_seq_kv_pattern(&q4, 3, 50, 33, "T4 slot 3 intact");
    verify_seq_kv_pattern(&q4, 0, 37, 33, "T4 seq 0 load_state prefix");

    b1_vmm::release_engine(&q4);
    std::printf("PASS T4: batch==4 shared-prefix cover() & load_state() materialize without stealing\n");
}

// =========================================================================
// T5: batch == 4 edge cases
// =========================================================================
static void test_batch4_edge_cases() {
    Qwen4 q4;
    q4.init_mock(/*batch=*/4, 1024, 0);

    // 5a: save_source_seq returns lent_to (3), not hardcoded 1
    fill_seq_pattern(&q4, 0, 44, 41);
    check(b1_vmm::try_copy_seq_move(&q4, 0, 3, [](Engine*, int, int64_t) {}, [](Engine*) {}),
          "T5a: move 0->3");
    q4.hold(0);
    check(b1_vmm::save_source_seq(&q4, 0, 32) == 3,
          "T5a: save_source_seq must return lent_to (3), not hardcoded 1");

    // 5b: copy_seq(0, to2) where lent_to == 3 and to2 == 2 (pos <= prefix_pos)
    //     Must copy from slot 3 -> slot 2 without stealing slot 3 or reading unmapped seq 0!
    q4.hold(0);
    q4.pos_ = 30;
    bool moved2 = b1_vmm::try_copy_seq_move(&q4, 0, 2, [](Engine*, int, int64_t) {}, [](Engine*) {});
    check(moved2, "T5b: copy_seq(0, 2) while lent_to==3 must succeed");
    check(q4.seq_mapped_bytes(3) == bytes_for_rows(44), "T5b: slot 3 must NOT be stolen");
    verify_seq_kv_pattern(&q4, 3, 44, 41, "T5b slot 3 intact");
    verify_seq_kv_pattern(&q4, 2, 30, 41, "T5b slot 2 copied from slot 3");
    verify_seq_ring_and_state(&q4, 2, 41, "T5b slot 2 ring/state");

    // 5c: copy_seq(src, 0) for src >= 1 on batch == 4 must NOT steal live slot src
    bool rev = b1_vmm::try_copy_seq_move(&q4, 3, 0, [](Engine*, int, int64_t) {}, [](Engine*) {});
    check(!rev, "T5c: copy_seq(3, 0) on batch=4 must return false (defer to upstream copy)");
    check(q4.seq_mapped_bytes(3) == bytes_for_rows(44), "T5c: slot 3 must remain intact");
    verify_seq_kv_pattern(&q4, 3, 44, 41, "T5c slot 3 intact after reverse attempt");

    // 5d: release_on_reset when bound_ == 3 (slot 3 finishes) unmaps slot 3 while keeping slot 2 intact
    q4.hold(3);
    int slot_reset_cb = 0;
    b1_vmm::release_on_reset(&q4, [&](Engine*) { ++slot_reset_cb; });
    check(q4.seq_mapped_bytes(3) == 0, "T5d: reset(slot 3) on batch=4 must unmap slot 3");
    check(q4.seq_mapped_bytes(2) == bytes_for_rows(30), "T5d: slot 2 must remain intact");
    verify_seq_kv_pattern(&q4, 2, 30, 41, "T5d slot 2 intact after slot 3 reset");

    // 5e: BGEN overwriting an occupied slot 2 unmaps old slot 2 slabs first
    q4.hold(0);
    q4.pos_ = 0;
    fill_seq_pattern(&q4, 0, 16, 77);
    int unmaps_before = q4.vmm_unmap_calls;
    check(b1_vmm::try_copy_seq_move(&q4, 0, 2, [](Engine*, int, int64_t) {}, [](Engine*) {}),
          "T5e: overwrite slot 2 must succeed");
    check(q4.vmm_unmap_calls > unmaps_before, "T5e: overwrite slot 2 must unmap stale slabs");
    check(q4.seq_mapped_bytes(2) == bytes_for_rows(16), "T5e: slot 2 must now hold 16 rows");
    verify_seq_kv_pattern(&q4, 2, 16, 77, "T5e slot 2 new data");

    b1_vmm::release_engine(&q4);
    std::printf("PASS T5: batch==4 edge cases (save_source_seq, lent->other, reverse, slot reset, overwrite)\n");
}

int main() {
    test_batch1_compat();
    test_batch4_eligibility();
    test_batch4_disjoint();
    test_batch4_shared_prefix_reclaim();
    test_batch4_edge_cases();
    std::printf("ALL_B4_VMM_MULTI_SLOT_LEASE_TESTS_PASS\n");
    return 0;
}
"""


class TestB4VmmMultiSlotLease(unittest.TestCase):
    def test_static_header_and_caller_contracts(self) -> None:
        """Verify structural invariants on b1_vmm_lease.hpp and its callers."""
        self.assertTrue(LEASE_HPP.exists(), f"Missing {LEASE_HPP}")
        hdr = LEASE_HPP.read_text(encoding="utf-8")

        # Must support generalized lent_to >= 1 rather than hardcoded bool lent_0_to_1
        self.assertIn("lent_to", hdr, "b1_vmm_lease.hpp must track int lent_to for batch >= 1")
        self.assertNotRegex(
            hdr,
            r"cur->opt_\.batch\s*!=\s*1",
            "eligible() must not hard-reject opt_.batch > 1 for Qwen4",
        )
        # save_source_seq must return lent_to, not hardcoded `return 1;`
        m = re.search(r"save_source_seq\([^)]*\)\s*\{(.*?)\n\}", hdr, re.S)
        self.assertIsNotNone(m, "save_source_seq not found in b1_vmm_lease.hpp")
        self.assertNotIn("return 1;", m.group(1), "save_source_seq must return st.lent_to, not hardcoded 1")

        # Verify no caller in features/turboquant-kv/src/ references removed lent_0_to_1
        for src in (SEAMS_CUDA_CPP, SEAMS_HIP_CPP, QWEN4_HIP_CPP):
            text = src.read_text(encoding="utf-8")
            self.assertNotIn("lent_0_to_1", text, f"{src.name} still references lent_0_to_1")

        # Verify seams_cuda.cpp release_on_reset callback remains guarded on cur->bound_ == 1
        cuda_text = SEAMS_CUDA_CPP.read_text(encoding="utf-8")
        self.assertIn(
            "herd::turbo_kv::b1_vmm::release_on_reset(e,",
            cuda_text,
            "seams_cuda.cpp release_on_reset hook missing",
        )

    def test_cpp17_host_mock_cct_matrix(self) -> None:
        """Compile and run the real b1_vmm_lease.hpp against the memory-trapping C++17 mock."""
        with tempfile.TemporaryDirectory(prefix="b4_vmm_lease_qa_") as td:
            root = Path(td)
            (root / "herd").mkdir()
            (root / "herd" / "env.hpp").write_text(MOCK_ENV_HPP, encoding="utf-8")
            (root / "runtime.hpp").write_text(MOCK_RUNTIME_HPP, encoding="utf-8")
            (root / "engine.hpp").write_text(MOCK_ENGINE_HPP, encoding="utf-8")
            (root / "qwen4.hpp").write_text(MOCK_QWEN4_HPP, encoding="utf-8")
            (root / "qwen35.hpp").write_text(MOCK_QWEN35_HPP, encoding="utf-8")
            harness = root / "harness.cpp"
            harness.write_text(HARNESS_CPP, encoding="utf-8")
            binary = root / "harness_bin"

            compile_cmd = [
                "g++",
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{root}",
                f"-I{LEASE_HPP.parent}",
                str(harness),
                "-o",
                str(binary),
            ]
            cproc = subprocess.run(compile_cmd, capture_output=True, text=True)
            self.assertEqual(
                cproc.returncode,
                0,
                f"C++17 host-mock compile failed:\nSTDOUT:\n{cproc.stdout}\nSTDERR:\n{cproc.stderr}",
            )

            rproc = subprocess.run([str(binary)], capture_output=True, text=True, timeout=30)
            self.assertEqual(
                rproc.returncode,
                0,
                f"C++17 host-mock execution failed:\nSTDOUT:\n{rproc.stdout}\nSTDERR:\n{rproc.stderr}",
            )
            self.assertIn("ALL_B4_VMM_MULTI_SLOT_LEASE_TESTS_PASS", rproc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
