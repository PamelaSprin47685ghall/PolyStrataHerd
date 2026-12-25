#!/usr/bin/env python3
"""Adversarial CCT State-Machine Oracle & Static Contract Suite:
Single-Owner `--batch 1` VMM Slab Lease (`B1VmmLease`) across TP3/PP2 Engine Chains.

Ordered Requirements (N = 4):
  R1_STATE_MACHINE_6_TRANSITIONS_CCT_ORACLE :
      C++20 multi-rank (`e0 -> e1 -> e2`) state-machine CCT oracle modeling all 6
      `B1VmmLease` transitions:
        (1) `copy_seq(0, 1)` (BGEN 0 admit: swap slabs 0->1, unmap target first,
            copy `state_` + `per==0` ring, increment `++rec_call_` before
            `drop_recordings()`),
        (2) `copy_seq(1, 0)` (`from_slot()` multi-turn exact continuation),
        (3) `load_state(pos <= prefix_pos)` on seq 0 (partial prefix rewind),
        (4) `cover(end)` on seq 0 while `lent_0_to_1` (exact-end continuation),
        (5) `reset()` on seq 0 while `lent_0_to_1` (unrelated prompt frees seq 1),
        (6) `q4save(first, n)` on seq 0 while `lent_0_to_1` (park reads from seq 1),
      plus multi-turn sequences, `--batch 0` / `--batch 2` no-op safety, escape
      hatch `HERD_B1_VMM_MOVE=0`, fail-closed `batch_step` unmapped-seq trap, and
      stale-graph mutant check proving omitting `++rec_call_` leaves stale VA graphs.
      Verifies peak simultaneously mapped VMM slabs NEVER exceeds 1.0x under `--batch 1`
      across all 3 ranks and every prefix row stays bit-exact!
  R2_B1_VMM_LEASE_HEADER_AND_GRAPH_INVALIDATION :
      Verify `features/turboquant-kv/include/b1_vmm_lease.hpp` exists, defines
      `B1VmmLease`, increments `rec_call_` BEFORE `drop_recordings()`, and
      exposes the fail-closed escape hatch (`HERD_ROCM_B1_VMM_MOVE` / `HERD_B1_VMM_MOVE`).
  R3_TCO_NEXT_CHAIN_WALK_AND_WIRING :
      Verify HIP `seams.cpp` + `qwen4_hip.cpp` (and/or `b1_vmm_lease.hpp`) walk
      `->next_` with a `thread_local` depth guard across `copy_seq`, `reset`, and
      `load_state`, handle `q4save` reading from seq 1 while lent, and wire
      `B1VmmLease` into `cover_turbo` / `q4save`.
  R4_SEAMS_CUDA_LOCKED_LINES_PRESERVED :
      Verify `features/turboquant-kv/src/seams_cuda.cpp` preserves all 4 locked
      verbatim lines from `musa_wave_x43_*` and `musa_wave_x5b_*` suites.
"""

from __future__ import annotations

import hashlib
import pathlib
import re
import subprocess
import tempfile
import unittest
from typing import List

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
HDR_LEASE = REPO_ROOT / "features" / "turboquant-kv" / "include" / "b1_vmm_lease.hpp"
SRC_SEAMS_HIP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "seams.cpp"
SRC_Q4_HIP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "qwen4_hip.cpp"
SRC_SEAMS_CUDA = REPO_ROOT / "features" / "turboquant-kv" / "src" / "seams_cuda.cpp"

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_b1_vmm_lease_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)


def strip_cpp_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        if c in ('"', "'"):
            q = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif ch == q:
                    break
            continue
        out.append(c)
        i += 1
    return "".join(out)


ORACLE_CPP = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct VmmSlab {
    uint64_t va_id = 0; // Unique VA identity to detect stale graph captures
    int64_t mapped_rows = 0;
    std::vector<uint64_t> kv_rows_data; // Deterministic per-row fingerprint
};

struct RecordedGraph {
    uint64_t call_id = 0;
    int recorded_seq = 0;
    uint64_t bound_va_id = 0;
};

struct SeqSlot {
    VmmSlab kv;
    int64_t pos = 0;
    uint64_t state_sig = 0;    // GDN recurrent state (copied, NOT swapped)
    uint64_t raw_ring_sig = 0; // per==0 idx_raw_ring (copied, NOT swapped)
};

struct LeaseState {
    bool lent_0_to_1 = false;
    int64_t prefix_pos = 0;
};

struct MockEngine {
    int rank = 0;
    int batch = 1;
    bool vmm = true;
    bool kv_grow = true;
    bool pool_on = false;
    bool lease_enabled = true;
    bool bug_omit_inc_rec_call = false;

    int bound = 0;
    uint64_t rec_call = 1;
    uint64_t next_va_id = 100;
    std::vector<SeqSlot> seqs;
    std::vector<RecordedGraph> graphs;
    LeaseState lease;
    std::unique_ptr<MockEngine> next;

    int64_t peak_mapped_rows = 0;

    MockEngine(int r, int b, bool lease_on) : rank(r), batch(b), lease_enabled(lease_on) {
        const int nseq = (b == 0) ? 1 : (b + 1);
        seqs.resize(size_t(nseq));
        for (int s = 0; s < nseq; ++s) {
            seqs[size_t(s)].kv.va_id = next_va_id++;
        }
    }

    bool b1_active() const {
        return lease_enabled && batch == 1 && vmm && kv_grow && !pool_on && seqs.size() >= 2;
    }

    int64_t total_mapped_rows() const {
        int64_t tot = 0;
        for (const auto& s : seqs) tot += s.kv.mapped_rows;
        return tot;
    }

    void record_watermark() {
        peak_mapped_rows = std::max(peak_mapped_rows, total_mapped_rows());
    }

    // Mirrors upstream Engine::drop_recordings() (engine.cpp:9080: skips graphs with call == rec_call!)
    void drop_recordings() {
        std::vector<RecordedGraph> kept;
        for (const auto& g : graphs) {
            if (g.call_id == rec_call) kept.push_back(g);
        }
        graphs.swap(kept);
    }

    void capture_graph_for_bound() {
        graphs.push_back({rec_call, bound, seqs[size_t(bound)].kv.va_id});
    }

    void assert_no_stale_graphs() const {
        for (const auto& g : graphs) {
            const auto& s = seqs[size_t(g.recorded_seq)];
            if (s.kv.va_id != g.bound_va_id || s.kv.mapped_rows <= 0) {
                throw std::runtime_error("STALE_GRAPH_VA_AFTER_SWAP");
            }
        }
    }

    void vmm_unmap_seq(int s) {
        seqs[size_t(s)].kv.mapped_rows = 0;
        seqs[size_t(s)].kv.kv_rows_data.clear();
        // Native amdgpu STRATA_VMM_RELEASE_WITH_ADDRESSES frees+re-reserves VA
        seqs[size_t(s)].kv.va_id = next_va_id++;
    }

    void swap_kv_slabs(int a, int b, bool unmap_target_first) {
        if (!bug_omit_inc_rec_call) ++rec_call;
        drop_recordings();
        if (unmap_target_first) vmm_unmap_seq(b);
        std::swap(seqs[size_t(a)].kv, seqs[size_t(b)].kv);
        record_watermark();
    }

    void cover_single(int64_t end) {
        if (b1_active() && bound == 0 && lease.lent_0_to_1) {
            swap_kv_slabs(1, 0, true);
            lease.lent_0_to_1 = false;
            lease.prefix_pos = 0;
        }
        auto& sl = seqs[size_t(bound)];
        if (end > sl.kv.mapped_rows) {
            sl.kv.mapped_rows = end;
            sl.kv.kv_rows_data.resize(size_t(end), 0);
        }
        record_watermark();
    }

    void prefill_range(int64_t start, int64_t count, uint64_t req_tag) {
        for (MockEngine* cur = this; cur; cur = cur->next.get()) {
            cur->bound = 0;
            cur->cover_single(start + count);
            auto& sl = cur->seqs[0];
            for (int64_t i = start; i < start + count; ++i) {
                sl.kv.kv_rows_data[size_t(i)] = (req_tag << 32) ^ uint64_t(i) ^ (uint64_t(cur->rank) << 56);
            }
            sl.pos = start + count;
            sl.state_sig = (req_tag << 16) ^ uint64_t(sl.pos);
            sl.raw_ring_sig = (req_tag << 8) ^ uint64_t(sl.pos);
            cur->capture_graph_for_bound();
        }
    }

    void decode_tokens_on_seq(int seq, int count, uint64_t req_tag) {
        for (MockEngine* cur = this; cur; cur = cur->next.get()) {
            cur->bound = seq;
            auto& sl = cur->seqs[size_t(seq)];
            // Fail-closed batch_step guard: pos > 0 && kv_rows < pos must abort!
            if (sl.pos > 0 && sl.kv.mapped_rows < sl.pos) {
                throw std::runtime_error("FAIL_CLOSED_UNMAPPED_STEP_SEQ");
            }
            cur->cover_single(sl.pos + count);
            for (int i = 0; i < count; ++i) {
                int64_t p = sl.pos + i;
                sl.kv.kv_rows_data[size_t(p)] = (req_tag << 32) ^ uint64_t(p) ^ (uint64_t(cur->rank) << 56);
            }
            sl.pos += count;
            sl.state_sig = (req_tag << 16) ^ uint64_t(sl.pos);
            sl.raw_ring_sig = (req_tag << 8) ^ uint64_t(sl.pos);
            cur->capture_graph_for_bound();
        }
    }

    // Walks full ->next_ chain (simulating TCO-safe hook)
    void copy_seq(int from, int to) {
        for (MockEngine* cur = this; cur; cur = cur->next.get()) {
            if (from == to) continue;
            if (cur->b1_active() && ((from == 0 && to == 1) || (from == 1 && to == 0))) {
                if (from == 0 && to == 1) {
                    if (!cur->lease.lent_0_to_1) {
                        cur->swap_kv_slabs(0, 1, true);
                    }
                    cur->seqs[1].state_sig = cur->seqs[0].state_sig;
                    cur->seqs[1].raw_ring_sig = cur->seqs[0].raw_ring_sig;
                    cur->seqs[1].pos = cur->seqs[0].pos;
                    cur->lease.lent_0_to_1 = true;
                    cur->lease.prefix_pos = cur->seqs[0].pos;
                } else {
                    // 1 -> 0 exact continuation
                    cur->swap_kv_slabs(1, 0, true);
                    cur->seqs[0].state_sig = cur->seqs[1].state_sig;
                    cur->seqs[0].raw_ring_sig = cur->seqs[1].raw_ring_sig;
                    cur->seqs[0].pos = cur->seqs[1].pos;
                    cur->lease.lent_0_to_1 = false;
                    cur->lease.prefix_pos = 0;
                }
            } else {
                // Standard upstream copy_seq: maps dst to pos BEFORE copying (2x peak!)
                auto& s_from = cur->seqs[size_t(from)];
                auto& s_to = cur->seqs[size_t(to)];
                if (s_from.pos > s_to.kv.mapped_rows) {
                    s_to.kv.mapped_rows = s_from.pos;
                    s_to.kv.kv_rows_data.resize(size_t(s_from.pos), 0);
                }
                cur->record_watermark();
                for (int64_t i = 0; i < s_from.pos; ++i) {
                    s_to.kv.kv_rows_data[size_t(i)] = s_from.kv.kv_rows_data[size_t(i)];
                }
                s_to.pos = s_from.pos;
                s_to.state_sig = s_from.state_sig;
                s_to.raw_ring_sig = s_from.raw_ring_sig;
            }
        }
    }

    void load_state_seq0(int64_t pos, uint64_t saved_state_sig) {
        for (MockEngine* cur = this; cur; cur = cur->next.get()) {
            cur->bound = 0;
            if (cur->b1_active() && cur->lease.lent_0_to_1 && pos <= cur->lease.prefix_pos) {
                cur->swap_kv_slabs(1, 0, true);
                cur->lease.lent_0_to_1 = false;
                cur->lease.prefix_pos = 0;
            }
            cur->seqs[0].pos = pos;
            cur->seqs[0].state_sig = saved_state_sig;
        }
    }

    void reset_seq0() {
        for (MockEngine* cur = this; cur; cur = cur->next.get()) {
            cur->bound = 0;
            if (cur->b1_active() && cur->lease.lent_0_to_1) {
                // Reclaim seq 1's mapped slabs back onto seq 0 (0 vmm_unmap calls on seq 0's empty slab)
                cur->swap_kv_slabs(1, 0, true);
                cur->lease.lent_0_to_1 = false;
                cur->lease.prefix_pos = 0;
            }
            cur->seqs[0].pos = 0;
            cur->seqs[0].state_sig = 0;
        }
    }

    std::vector<uint64_t> q4save_seq0(int64_t first, int64_t n) {
        std::vector<uint64_t> out;
        out.reserve(size_t(n));
        int src_seq = 0;
        if (b1_active() && bound == 0 && lease.lent_0_to_1 && first + n <= lease.prefix_pos) {
            src_seq = 1;
        }
        const auto& sl = seqs[size_t(src_seq)];
        if (first + n > sl.kv.mapped_rows) throw std::runtime_error("SAVE_UNMAPPED_RANGE");
        for (int64_t i = first; i < first + n; ++i) {
            out.push_back(sl.kv.kv_rows_data[size_t(i)]);
        }
        return out;
    }
};

static std::unique_ptr<MockEngine> make_tp3_chain(int batch, bool lease_on) {
    auto e0 = std::make_unique<MockEngine>(0, batch, lease_on);
    auto e1 = std::make_unique<MockEngine>(1, batch, lease_on);
    auto e2 = std::make_unique<MockEngine>(2, batch, lease_on);
    e1->next = std::move(e2);
    e0->next = std::move(e1);
    return e0;
}

static void assert_all_ranks_peak_le(const MockEngine* root, int64_t max_rows, const char* tag) {
    for (const MockEngine* cur = root; cur; cur = cur->next.get()) {
        cur->assert_no_stale_graphs();
        if (cur->peak_mapped_rows > max_rows) {
            std::fprintf(stderr, "FAIL [%s] rank=%d peak_mapped=%lld > budget=%lld (double-mapped!)\n",
                         tag, cur->rank, (long long)cur->peak_mapped_rows, (long long)max_rows);
            std::exit(1);
        }
    }
}

int main() {
    constexpr int64_t k1M = 1048576 / 256; // Scaled 1:256 -> 4096 rows = 1M units (exact ratios)
    constexpr int64_t k512K = k1M / 2;
    constexpr int64_t k4K = 16;

    // Sequence A: Request #1 (1M prefill -> copy_seq(0,1) -> decode 64 -> q4save while lent
    //             -> copy_seq(1,0) exact continuation -> Request #2 (+4K) -> copy_seq(0,1) -> decode)
    {
        auto tp3 = make_tp3_chain(1, true);
        tp3->prefill_range(0, k1M, 0xA1u);
        tp3->copy_seq(0, 1);
        tp3->decode_tokens_on_seq(1, 8, 0xA2u);

        // Verify park/q4save on seq 0 while lent reads directly from seq 1 without perturbing seq 1!
        for (MockEngine* cur = tp3.get(); cur; cur = cur->next.get()) {
            cur->bound = 0;
            auto saved = cur->q4save_seq0(0, k1M);
            for (int64_t i = 0; i < k1M; ++i) {
                const uint64_t exp = (0xA1ull << 32) ^ uint64_t(i) ^ (uint64_t(cur->rank) << 56);
                if (saved[size_t(i)] != exp) {
                    std::fprintf(stderr, "FAIL [SeqA] q4save mismatch rank=%d i=%lld\n", cur->rank, (long long)i);
                    return 1;
                }
            }
            if (!cur->lease.lent_0_to_1 || cur->seqs[1].kv.mapped_rows != k1M + 8) {
                std::fprintf(stderr, "FAIL [SeqA] q4save perturbed seq 1 lease\n");
                return 1;
            }
        }

        // Exact continuation copy_seq(1, 0) + Request #2 (+4K)
        tp3->copy_seq(1, 0);
        tp3->prefill_range(k1M + 8, k4K, 0xA3u);
        tp3->copy_seq(0, 1);
        tp3->decode_tokens_on_seq(1, 4, 0xA4u);

        assert_all_ranks_peak_le(tp3.get(), k1M + 8 + k4K + 4, "SeqA_ExactCont");
        // Verify original prefix rows [0, k1M) still bit-exact on seq 1 across all 3 ranks!
        for (const MockEngine* cur = tp3.get(); cur; cur = cur->next.get()) {
            if (cur->seqs[0].kv.mapped_rows != 0) return 2;
            for (int64_t i = 0; i < k1M; ++i) {
                const uint64_t exp = (0xA1ull << 32) ^ uint64_t(i) ^ (uint64_t(cur->rank) << 56);
                if (cur->seqs[1].kv.kv_rows_data[size_t(i)] != exp) return 3;
            }
        }
    }

    // Sequence B: Partial prefix rewind via load_state(512K) while lent -> extend to 768K
    {
        auto tp3 = make_tp3_chain(1, true);
        tp3->prefill_range(0, k1M, 0xB1u);
        tp3->copy_seq(0, 1);
        tp3->decode_tokens_on_seq(1, 4, 0xB2u);
        tp3->load_state_seq0(k512K, 0x512u);
        tp3->prefill_range(k512K, k512K / 2, 0xB3u);
        tp3->copy_seq(0, 1);
        assert_all_ranks_peak_le(tp3.get(), k1M + 4, "SeqB_PartialRewind");
        for (const MockEngine* cur = tp3.get(); cur; cur = cur->next.get()) {
            for (int64_t i = 0; i < k512K; ++i) {
                const uint64_t exp = (0xB1ull << 32) ^ uint64_t(i) ^ (uint64_t(cur->rank) << 56);
                if (cur->seqs[1].kv.kv_rows_data[size_t(i)] != exp) return 4;
            }
        }
    }

    // Sequence C: Exact-end continuation via direct cover() on seq 0 while lent (no copy_seq(1,0))
    {
        auto tp3 = make_tp3_chain(1, true);
        tp3->prefill_range(0, k1M, 0xC1u);
        tp3->copy_seq(0, 1);
        tp3->decode_tokens_on_seq(1, 1, 0xC2u);
        // Direct cover on seq 0 reclaims slabs from seq 1 before growing!
        tp3->prefill_range(k1M, k4K, 0xC3u);
        assert_all_ranks_peak_le(tp3.get(), k1M + k4K, "SeqC_DirectCoverReclaim");
        for (const MockEngine* cur = tp3.get(); cur; cur = cur->next.get()) {
            if (cur->lease.lent_0_to_1 || cur->seqs[1].kv.mapped_rows != 0) return 5;
            for (int64_t i = 0; i < k1M; ++i) {
                const uint64_t exp = (0xC1ull << 32) ^ uint64_t(i) ^ (uint64_t(cur->rank) << 56);
                if (cur->seqs[0].kv.kv_rows_data[size_t(i)] != exp) return 6;
            }
        }
    }

    // Sequence D: Brand-new unrelated prompt -> reset() on seq 0 reclaims seq 1 slabs onto seq 0
    // without ROCm vmm_unmap churn, keeping seq 1 empty and peak mapped <= 1.0x across Request #2.
    {
        auto tp3 = make_tp3_chain(1, true);
        tp3->prefill_range(0, k1M, 0xD1u);
        tp3->copy_seq(0, 1);
        tp3->decode_tokens_on_seq(1, 8, 0xD2u);
        tp3->reset_seq0();
        for (const MockEngine* cur = tp3.get(); cur; cur = cur->next.get()) {
            if (cur->seqs[1].kv.mapped_rows != 0 || cur->seqs[0].kv.mapped_rows != k1M + 8) {
                std::fprintf(stderr, "FAIL [SeqD] reset did not reclaim seq 1 slabs onto seq 0!\n");
                return 7;
            }
        }
        tp3->prefill_range(0, k1M, 0xD3u);
        tp3->copy_seq(0, 1);
        assert_all_ranks_peak_le(tp3.get(), k1M + 8, "SeqD_ResetUnrelated");
    }

    // Sequence E: --batch 0 and --batch 2 must NOT activate B1VmmLease (multi-slot safety)
    {
        auto b0 = make_tp3_chain(0, true);
        if (b0->b1_active()) return 8;

        auto b2 = make_tp3_chain(2, true);
        if (b2->b1_active()) return 9;
        b2->prefill_range(0, k512K, 0xE1u);
        b2->copy_seq(0, 1);
        b2->copy_seq(0, 2);
        // Under --batch 2, seq 0, seq 1, and seq 2 all remain independently mapped (3x)!
        if (b2->seqs[0].kv.mapped_rows != k512K || b2->seqs[1].kv.mapped_rows != k512K ||
            b2->seqs[2].kv.mapped_rows != k512K) {
            return 10;
        }
    }

    // Sequence F: Escape hatch (lease_enabled = false) disables swap and reproduces 2x peak
    {
        auto off = make_tp3_chain(1, false);
        off->prefill_range(0, k512K, 0xF1u);
        off->copy_seq(0, 1);
        if (off->peak_mapped_rows != 2 * k512K) return 11;
    }

    // Sequence G: Hostile batch_step on seq 0 while lent (pos > 0 && kv_rows == 0) fails closed
    {
        auto tp3 = make_tp3_chain(1, true);
        tp3->prefill_range(0, k512K, 0x99u);
        tp3->copy_seq(0, 1);
        bool caught = false;
        try {
            tp3->decode_tokens_on_seq(0, 1, 0x9Au);
        } catch (const std::runtime_error& ex) {
            if (std::string(ex.what()) == "FAIL_CLOSED_UNMAPPED_STEP_SEQ") caught = true;
        }
        if (!caught) {
            std::fprintf(stderr, "FAIL [SeqG] hostile step on unmapped lent seq 0 did not fail closed\n");
            return 12;
        }
    }

    // Mutant check: Omitting ++rec_call before drop_recordings() leaves stale VA graph!
    {
        auto mut = make_tp3_chain(1, true);
        mut->bug_omit_inc_rec_call = true;
        mut->prefill_range(0, k512K, 0x77u);
        mut->copy_seq(0, 1);
        bool caught_stale = false;
        try {
            mut->assert_no_stale_graphs();
        } catch (const std::runtime_error& ex) {
            if (std::string(ex.what()) == "STALE_GRAPH_VA_AFTER_SWAP") caught_stale = true;
        }
        if (!caught_stale) {
            std::fprintf(stderr, "FAIL [Mutant] omitting ++rec_call did not trigger stale-VA detection\n");
            return 13;
        }
    }

    std::printf("B1_VMM_LEASE_ORACLE_OK\n");
    return 0;
}
"""


class B1VmmSingleOwnerLeaseTest(unittest.TestCase):
    def test_r1_cpp20_6_transition_state_machine_cct_oracle(self) -> None:
        h = hashlib.sha256(ORACLE_CPP.encode("utf-8")).hexdigest()[:16]
        src_p = BUILD_CACHE / f"b1_vmm_lease_oracle_{h}.cpp"
        bin_p = BUILD_CACHE / f"b1_vmm_lease_oracle_{h}.bin"
        if not bin_p.exists():
            src_p.write_text(ORACLE_CPP, encoding="utf-8")
            comp = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(src_p), "-o", str(bin_p)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(comp.returncode, 0, f"Oracle compile failed:\n{comp.stderr}")
        run = subprocess.run([str(bin_p)], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, f"Oracle failed (rc={run.returncode}):\n{run.stderr}\n{run.stdout}")
        self.assertIn("B1_VMM_LEASE_ORACLE_OK", run.stdout)

    def test_r2_b1_vmm_lease_header_graph_invalidation_and_escape_hatch(self) -> None:
        self.assertTrue(
            HDR_LEASE.exists(),
            f"Missing shared DRY lease header: {HDR_LEASE.relative_to(REPO_ROOT)}",
        )
        clean = strip_cpp_comments(HDR_LEASE.read_text(encoding="utf-8"))
        self.assertRegex(clean, r"\bstruct\s+B1VmmLease\b|\bclass\s+B1VmmLease\b", "b1_vmm_lease.hpp must define B1VmmLease")

        # Must increment rec_call_ BEFORE drop_recordings() so Engine::drop_recordings doesn't skip current rec_call_
        m_inc = re.search(r"\+\+\s*[A-Za-z_]\w*->rec_call_", clean)
        m_drop = re.search(r"->drop_recordings\s*\(\s*\)", clean)
        self.assertIsNotNone(m_inc, "b1_vmm_lease.hpp must increment `++cur->rec_call_` before dropping recordings")
        self.assertIsNotNone(m_drop, "b1_vmm_lease.hpp must call `drop_recordings()` during slab swap/unmap")
        assert m_inc is not None and m_drop is not None
        self.assertLess(
            m_inc.start(),
            m_drop.start(),
            "`++cur->rec_call_` MUST precede `cur->drop_recordings()` (engine.cpp:9080 skips graphs with call==rec_call_!)",
        )

        # Escape hatch env var present
        has_env = ("HERD_B1_VMM_MOVE" in clean) or ("HERD_ROCM_B1_VMM_MOVE" in clean)
        self.assertTrue(
            has_env,
            "b1_vmm_lease.hpp must provide fail-closed HERD_B1_VMM_MOVE / HERD_ROCM_B1_VMM_MOVE escape hatch",
        )

    def test_r3_tco_next_chain_walk_and_hip_wiring(self) -> None:
        self.assertTrue(HDR_LEASE.exists(), "b1_vmm_lease.hpp must exist for wiring check")
        lease_txt = strip_cpp_comments(HDR_LEASE.read_text(encoding="utf-8"))
        seams_txt = strip_cpp_comments(SRC_SEAMS_HIP.read_text(encoding="utf-8"))
        q4_hip_txt = strip_cpp_comments(SRC_Q4_HIP.read_text(encoding="utf-8"))
        combined = lease_txt + "\n" + seams_txt + "\n" + q4_hip_txt

        self.assertIn("b1_vmm_lease.hpp", seams_txt + "\n" + q4_hip_txt, "HIP TUs must include b1_vmm_lease.hpp")
        self.assertRegex(
            combined,
            r"thread_local\s+int\b",
            "TCO-safe Engine::next_ walker must use a `thread_local int` depth guard",
        )
        self.assertRegex(
            seams_txt + "\n" + lease_txt,
            r"->next_\.get\s*\(\s*\)",
            "HIP copy_seq/reset hooks must walk `->next_.get()` so GCC/Clang TCO never skips TP3 ranks 1 & 2",
        )
        # Verify q4save handles lent_0_to_1 (reading from seq 1)
        self.assertRegex(
            q4_hip_txt + "\n" + lease_txt,
            r"lent_0_to_1",
            "B1VmmLease wiring must handle lent_0_to_1 state across cover/load_state/reset/save",
        )

    def test_r4_seams_cuda_locked_lines_preserved(self) -> None:
        raw = SRC_SEAMS_CUDA.read_text(encoding="utf-8")
        locked = (
            "if (!q4_vmm && (!p || !*p)) cfg.min_seal_keys = std::max(16384, cfg.min_seal_keys);",
            "if (q4_vmm || q35_vmm)",
            "if (q4_vmm && (!providers[1] || !q4compressed(e)))",
            "if (!saw() || q4_vmm || extensions_active())",
        )
        for line in locked:
            self.assertIn(
                line,
                raw,
                f"Locked seams_cuda.cpp line was altered or removed: {line}",
            )

    def test_r5_musa_hot_tail_and_q4load_coherence_wiring(self) -> None:
        cuda_txt = strip_cpp_comments(SRC_SEAMS_CUDA.read_text(encoding="utf-8"))
        hip_txt = strip_cpp_comments(SRC_Q4_HIP.read_text(encoding="utf-8"))

        # Both ROCm and MUSA q4load must invoke e->cover(first + n) before writing KV planes
        # so conversations.hpp from_pinned()/enter() load_rows safely reclaims a lent slab first.
        for label, txt in (("qwen4_hip.cpp", hip_txt), ("seams_cuda.cpp", cuda_txt)):
            m = re.search(r"\bvoid\s+q4load\s*\([^)]*\)\s*\{([\s\S]*?)\n\}", txt)
            self.assertIsNotNone(m, f"{label}: missing q4load definition")
            assert m is not None
            body = m.group(1)
            self.assertIn("e->cover(first + n)", body, f"{label}: q4load must call e->cover(first + n)")
            self.assertLess(
                body.index("e->cover(first + n)"),
                body.index("q4planes("),
                f"{label}: q4load must call e->cover(first + n) before q4planes() writes",
            )

        # MUSA seams_cuda.cpp must flush hot-tail before copy_seq swap and guard reclaim restores with kv_rows
        self.assertIn("q4_flush_hot_tail_layer", cuda_txt, "seams_cuda.cpp must flush hot-tail before VMM swap")
        self.assertIn(
            "q4->pos_ > 0 && q4->kv_rows_ >= q4->pos_",
            cuda_txt,
            "seams_cuda.cpp cover reclaim must verify kv_rows_ >= pos_ before hot-tail restore",
        )
        self.assertIn(
            "p0 > 0 && cur->seqs_[0].kv_rows >= p0",
            cuda_txt,
            "seams_cuda.cpp reset release must verify seqs_[0].kv_rows >= p0 before hot-tail restore",
        )
        self.assertIn(
            "(pos > 0 && q4->kv_rows_ >= pos) ? kHotTailColdAhead : kHotTailSync",
            cuda_txt,
            "seams_cuda.cpp load_state reclaim must guard ColdAhead marking with kv_rows_ >= pos",
        )

    def test_r6_tp3_draft_parallel_prologue_no_raw_tls_rows_capture(self) -> None:
        overlay_path = REPO_ROOT / "features/grouped-moe/tests/rocm_tp3_draft_commit_overlay.py"
        if not overlay_path.is_file():
            self.skipTest("optional local TP3 draft-commit overlay not present in checkout")
        txt = overlay_path.read_text(encoding="utf-8")
        m = re.search(
            r"const bool parallel_prologue = sym_tp3_draft_parallel_prologue_enabled\(\);"
            r"([\s\S]*?)if \(parallel_prologue\)",
            txt,
        )
        self.assertIsNotNone(m, "Could not locate prepare_draft_rank prologue block in overlay")
        assert m is not None
        block = m.group(1)
        self.assertRegex(
            block,
            r"\brows_shared\b[^\n;]*=\s*rows\s*;",
            "prepare_draft_rank must bind main-thread pointer `rows_shared = rows` before parallel dispatch",
        )
        self.assertIn(
            "rows_shared[r][k] = {sk, pos_arr[k], nullptr};",
            block,
            "prepare_draft_rank must write through `rows_shared[r][k]` so worker threads do not write private TLS",
        )
        self.assertNotRegex(
            block,
            r"(?<!_)rows\[r\]\[k\]\s*=",
            "prepare_draft_rank must never assign raw thread_local `rows[r][k]` inside sym_tp3_run_parallel_3",
        )

    def test_r7_disjoint_reset_reclaims_slabs_without_rocm_vmm_unmap_churn(self) -> None:
        clean = strip_cpp_comments(HDR_LEASE.read_text(encoding="utf-8"))
        m = re.search(r"\binline\s+void\s+release_on_reset\s*\([^)]*\)\s*\{([\s\S]*?)\n\}", clean)
        self.assertIsNotNone(m, "Missing release_on_reset in b1_vmm_lease.hpp")
        assert m is not None
        body = m.group(1)
        self.assertIn(
            "swap_kv_slabs(cur, 1, 0, true)",
            body,
            "release_on_reset must reclaim seq 1's mapped slabs onto seq 0 via swap_kv_slabs(cur, 1, 0, true)",
        )
        self.assertNotIn(
            "unmap_seq_kv(cur, 1)",
            body,
            "release_on_reset must NOT call unmap_seq_kv(cur, 1) (causes 10-21s native ROCm vmm_unmap churn)",
        )


if __name__ == "__main__":
    unittest.main()
