#!/usr/bin/env python3
"""Run the MUSA fused GDN normalization on a host CTA simulator.

This checks the FP32 reduction tree and shared-memory ordering. It does not
check MUSA instruction selection, timing, or the upstream convolution.
"""

import pathlib
import re
import subprocess
import tempfile
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[3]
GDN = ROOT / "features/leapquant-v3/src/gdn_leap.hip"


def closing_brace(src, opening):
    depth = 1
    for end in range(opening + 1, len(src)):
        depth += (src[end] == "{") - (src[end] == "}")
        if depth == 0:
            return end + 1
    raise AssertionError("unterminated normalization body")


def function(src, name):
    match = re.search(r"\b(?:void|float)\s+" + name + r"\s*\(", src)
    if match is None:
        return ""
    opening = src.index("{", match.end())
    return src[match.start():closing_brace(src, opening)]


def checked_pointers(src):
    # The helper and the normalization stage only borrow float pointers from
    # shared memory. Keep those borrows visible to the simulator.
    return re.sub(r"\bfloat\s*\*", "Cell*", src)


PROBE = r'''
#define __MUSA_BUILD__ 1
#include <ucontext.h>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>

constexpr int kHeadDim = 128;
constexpr int kThreads = 512;
constexpr int kWarp = 32;

struct Scenario {
    const char* name;
    int rows;
    float eps;
    std::array<float, 2 * kHeadDim> qk[2]{};
};

enum class Fault { none, reverse_tree, overwrite_before_retire, alias_head_norms };
enum class Wait { ready, block, shuffle, done };

struct Lane {
    ucontext_t context;
    alignas(std::max_align_t) char stack[16384];
    Wait wait = Wait::ready;
    int barriers = 0;
    int offset = 0;
    float shuffle_in = 0;
    float shuffle_out = 0;
};

struct Cell {
    operator float() const;
    Cell& operator=(float v);
    float value = 0;
    int written_at = -1;
    int writer = -1;
    mutable int read_at = -1;
    mutable int reader = -1;
};

struct Cta {
    const Scenario& input;
    bool exact;
    Fault fault;
    std::unique_ptr<Lane[]> lanes{new Lane[kThreads]};
    ucontext_t host{};
    std::exception_ptr error;
    int tid = 0;
    int phase = 0;
    Cell s_q[kHeadDim], s_k[kHeadDim], s_warp[16];
    std::array<float, 2 * kHeadDim> result[2]{};
};

static Cta* active;

Cell::operator float() const {
    if (written_at < 0 || (written_at == active->phase && writer != active->tid)) {
        throw std::runtime_error("shared read before publish");
    }
    if (read_at != active->phase) {
        read_at = active->phase;
        reader = active->tid;
    } else if (reader != active->tid) {
        reader = kThreads;
    }
    return value;
}

Cell& Cell::operator=(float v) {
    if ((read_at == active->phase && reader != active->tid) ||
        (written_at == active->phase && writer != active->tid)) {
        throw std::runtime_error("shared overwrite before readers retire");
    }
    written_at = active->phase;
    writer = active->tid;
    value = v;
    return *this;
}

static void pause(Wait kind) {
    Lane& lane = active->lanes[active->tid];
    lane.wait = kind;
    if (swapcontext(&lane.context, &active->host) != 0) {
        throw std::runtime_error("cannot suspend host lane");
    }
}

static void __syncthreads() {
    const int barrier = active->lanes[active->tid].barriers++;
    if (active->fault != Fault::overwrite_before_retire || barrier != 1) {
        pause(Wait::block);
    }
}

static float __shfl_xor_sync(uint32_t mask, float v, int off) {
    if (mask != 0xffffffffu || off <= 0 || off >= kWarp) {
        throw std::runtime_error("invalid warp exchange");
    }
    Lane& lane = active->lanes[active->tid];
    lane.shuffle_in = v;
    lane.offset = off;
    pause(Wait::shuffle);
    return lane.shuffle_out;
}

static float host_rsqrtf(float x) { return 1.0f / std::sqrt(x); }
#define rsqrtf host_rsqrtf

@HELPER@

template <bool EXACT_SQRT>
static void normalize_lane(int tid) {
    constexpr bool INLINE_L2_QK = true;
    auto& s_q = active->s_q;
    auto& s_k = active->s_k;
    auto& s_warp = active->s_warp;
    const float eps = active->input.eps;
    for (int t = 0; t < active->input.rows; ++t) {
        const float qk_val = tid < 2 * kHeadDim ? active->input.qk[t][tid] : 0.0f;
        @NORMALIZE@
        // A consumer in each head reads another lane's result before the next row.
        if (tid < 2 * kHeadDim) {
            const int pos = (tid + 17) % kHeadDim;
            const int head = tid / kHeadDim;
            active->result[t][head * kHeadDim + pos] = (head == 0 ? s_q : s_k)[pos];
        }
        __syncthreads();
    }
}

static void enter_lane() {
    try {
        if (active->exact) normalize_lane<true>(active->tid);
        else normalize_lane<false>(active->tid);
    } catch (...) {
        active->error = std::current_exception();
    }
    active->lanes[active->tid].wait = Wait::done;
}

static bool all_waiting(const Cta& cta, Wait kind, int first, int end) {
    for (int t = first; t < end; ++t) {
        if (cta.lanes[t].wait != kind) return false;
    }
    return true;
}

static void simulate(Cta& cta) {
    active = &cta;
    for (int t = 0; t < kThreads; ++t) {
        Lane& lane = cta.lanes[t];
        if (getcontext(&lane.context) != 0) throw std::runtime_error("cannot read host context");
        lane.context.uc_stack.ss_sp = lane.stack;
        lane.context.uc_stack.ss_size = sizeof(lane.stack);
        lane.context.uc_stack.ss_flags = 0;
        lane.context.uc_link = &cta.host;
        makecontext(&lane.context, enter_lane, 0);
    }

    for (int step = 0; step < 100; ++step) {
        for (int t = 0; t < kThreads; ++t) {
            if (cta.lanes[t].wait != Wait::ready) continue;
            cta.tid = t;
            if (swapcontext(&cta.host, &cta.lanes[t].context) != 0) {
                throw std::runtime_error("cannot resume host lane");
            }
            if (cta.error) std::rethrow_exception(cta.error);
        }
        if (all_waiting(cta, Wait::done, 0, kThreads)) return;
        if (all_waiting(cta, Wait::block, 0, kThreads)) {
            ++cta.phase;
            if (cta.fault == Fault::alias_head_norms && cta.phase == 2) {
                cta.s_warp[4].value = cta.s_warp[0].value;
            }
            for (int t = 0; t < kThreads; ++t) cta.lanes[t].wait = Wait::ready;
            continue;
        }
        bool exchanged = false;
        for (int warp = 0; warp < kThreads; warp += kWarp) {
            if (!all_waiting(cta, Wait::shuffle, warp, warp + kWarp)) continue;
            const int off = cta.lanes[warp].offset;
            const int mask = cta.fault == Fault::reverse_tree && cta.phase == 1 && off <= 8
                             ? 8 / off : off;
            for (int l = 0; l < kWarp; ++l) {
                Lane& lane = cta.lanes[warp + l];
                if (lane.offset != off) throw std::runtime_error("divergent warp exchange");
                lane.shuffle_out = cta.lanes[warp + (l ^ mask)].shuffle_in;
                lane.wait = Wait::ready;
            }
            exchanged = true;
        }
        if (!exchanged) throw std::runtime_error("divergent CTA barrier or incomplete warp exchange");
    }
    throw std::runtime_error("host CTA exceeded its step bound");
}

static float squared_norm(const float* x, bool exact) {
    const int reference_order[] = {16, 32, 64, 1, 2, 4, 8};
    const int previous_order[] = {16, 8, 4, 2, 1, 32, 64};
    float parts[kHeadDim];
    for (int i = 0; i < kHeadDim; ++i) parts[i] = x[i] * x[i];
    int complete = 0;
    for (int step = 0; step < 7; ++step) {
        const int offset = exact ? reference_order[step] : previous_order[step];
        complete |= offset;
        for (int i = 0; i < kHeadDim; ++i) {
            if ((i & complete) == 0) parts[i] += parts[i | offset];
        }
    }
    return parts[0];
}

static uint32_t bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof(v));
    return u;
}

static void verify(const Scenario& input, bool exact, Fault fault = Fault::none) {
    Cta cta{input, exact, fault};
    simulate(cta);
    for (int t = 0; t < input.rows; ++t) {
        for (int head = 0; head < 2; ++head) {
            const int base = head * kHeadDim;
            const float* x = input.qk[t].data() + base;
            const float norm = squared_norm(x, exact) + input.eps;
            for (int i = 0; i < kHeadDim; ++i) {
                float expected = exact ? x[i] / std::sqrt(norm) : x[i] * rsqrtf(norm);
                if (head == 0) expected *= 1.0f / std::sqrt(float(kHeadDim));
                const float actual = cta.result[t][base + i];
                if (bits(actual) != bits(expected)) {
                    std::cerr << input.name << " exact=" << exact << " row=" << t << " head=" << head
                              << " index=" << i << ": " << std::hexfloat << actual
                              << " != " << expected << std::defaultfloat << '\n';
                    throw std::runtime_error("normalized value differs from reference");
                }
            }
        }
    }
}

static void reject_fault(const Scenario& input, Fault fault, const char* expected) {
    try {
        verify(input, true, fault);
    } catch (const std::runtime_error& error) {
        if (std::strcmp(error.what(), expected) == 0) return;
        throw;
    }
    throw std::runtime_error("host CTA missed a normalization fault");
}

int main() {
    Scenario transition{"zero-Q and fixed K; next row has distinct heads", 2, 1e-6f};
    auto* k = transition.qk[0].data() + kHeadDim;
    k[0] = 1.0f;
    for (int i = 32; i < 36; ++i) k[i] = 0x1p-12f;
    for (int i = 0; i < kHeadDim; ++i) {
        transition.qk[1][i] = std::ldexp(float((i * 13) % 17 - 8), -8);
        transition.qk[1][kHeadDim + i] = std::ldexp(float((i * 23) % 89 - 44), -5);
    }
    if (squared_norm(k, true) != 0x1.000002p+0f || squared_norm(k, false) != 0x1.000004p+0f ||
        1.0f / std::sqrt(squared_norm(k, true) + transition.eps) != 0x1.fffff0p-1f) {
        std::cerr << "fixed binary32 witness does not distinguish the required reduction trees\n";
        return 2;
    }

    Scenario tree{"small terms at lanes 1 and 3", 1, 0x1p-23f};
    tree.qk[0][kHeadDim] = 1.0f;
    tree.qk[0][kHeadDim + 1] = tree.qk[0][kHeadDim + 3] = 0x1p-12f;
    tree.qk[0][6] = -1.0f;

    Scenario scale{"large Q and subnormal squared K", 1, 1e-6f};
    for (int i = 0; i < kHeadDim; ++i) {
        scale.qk[0][i] = std::ldexp(float(i % 11 - 5), 57);
        scale.qk[0][kHeadDim + i] = std::ldexp(float(i % 13 - 6), -73);
    }
    try {
        for (const Scenario* input : {&transition, &tree, &scale}) {
            verify(*input, true);
            verify(*input, false);
        }
        reject_fault(tree, Fault::reverse_tree, "normalized value differs from reference");
        reject_fault(transition, Fault::overwrite_before_retire, "shared read before publish");
        reject_fault(transition, Fault::alias_head_norms, "normalized value differs from reference");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
'''


class GdnSeqs4ExactSumTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = re.sub(r"//[^\n]*|/\*.*?\*/", "", GDN.read_text(encoding="utf-8"), flags=re.S)
        cls.body = function(src, "leap_q4_gdn_raw_fp16_head32_512_musa_body")
        cls.helper = function(src, "musa_fold_sum128_lane")

    def test_normalization_matches_reference_for_each_head_and_row(self):
        body = self.body
        match = re.search(r"if constexpr\s*\(INLINE_L2_QK\)\s*\{", body)
        self.assertIsNotNone(match, "fused normalization body is missing")
        norm = body[match.start():closing_brace(body, match.end() - 1)]
        probe = PROBE.replace("@HELPER@", checked_pointers(self.helper)).replace("@NORMALIZE@", checked_pointers(norm))
        with tempfile.TemporaryDirectory() as work:
            exe = pathlib.Path(work) / "gdn-seqs4-normalization"
            build = subprocess.run(
                ["c++", "-std=c++17", "-O1", "-fno-fast-math", "-ffp-contract=off", "-x", "c++", "-", "-o", str(exe)],
                input=probe, capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([exe], capture_output=True, text=True, timeout=10)
        self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
