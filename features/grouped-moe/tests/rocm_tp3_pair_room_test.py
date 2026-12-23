#!/usr/bin/env python3
"""Exercise the TP3 sparse-pair key against the pinned engine's sizing code."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

FEATURE = Path(__file__).resolve().parents[1]
POLY = FEATURE.parents[1] / 'third_party/upstream/engine/src/poly'


def function(source, signature):
    start = source.index(signature)
    depth = 0
    for end in range(source.index('{', start), len(source)):
        depth += (source[end] == '{') - (source[end] == '}')
        if depth == 0:
            return source[start:end + 1]
    raise ValueError(signature)


FIXTURE = r'''
#include "rocm_tp3_pair_room.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <vector>
namespace gm = herd::grouped_moe;
struct Engine {
    enum class KvFmt { kFp16, kQ8_0 };
    struct { int max_context = 4096; KvFmt kv_format = KvFmt::kFp16; bool dump = false; } opt_;
    int64_t pos_ = 0;
    int lo_ = 0, hi_ = 40;
    int room(int) const;
    int room_key(int) const;
    virtual int head_key(int, int) const = 0;
};
struct Qwen4 : Engine {
    struct Block { bool gdn = true; int idx_block = 0; };
    std::array<Block, 41> blocks_{};
    Qwen4() { for (int i = 3; i < hi_; i += 4) blocks_[i] = {false, 4}; blocks_[40] = {false, 4}; }
    int idx_top_k_ = 2048, kv_rs_ = 0, ring = 0, rec_n_ = 1;
    bool at_ = true, step_snap_ = true, df2_ = false, basin = false;
    struct Basin { int resident_tokens() const { return 64; } } *basinkv_ = nullptr;
    bool basinkv_on() const { return basin; }
    int kv_ring() const { return ring; }
    int head_key(int, int) const override;
};
'''


def host_source():
    engine = (POLY / 'engine.cpp').read_text()
    qwen = (POLY / 'qwen4.cpp').read_text()
    return '\n'.join((FIXTURE, function(engine, 'int Engine::room('),
                      function(engine, 'int Engine::room_key('), function(qwen, 'int Qwen4::head_key(')))


CASES = r'''
int main() {
    Qwen4 q[3];
    int seq[] = {1, 1, 2, 2}, snap[] = {0, -1, 1, -1};
    std::array<int64_t, 4> at = {2047, 2048, 2050, 2051};
    auto plan = [&](int n = 4, bool ple = true, bool exact = false) {
        return gm::tp3_pair_room(q, q+1, q+2, n, seq, snap, at.data(), ple, exact);
    };
    auto old = gm::Tp3PairRoom{}.key_space();
    assert(plan().key_space() != old);
    for (int n : {1, 2, 3, 5, 8, 32}) assert(plan(n).key_space() == old);
    assert(plan(4, false).key_space() == old && plan(4, true, true).key_space() == old);
    assert(!gm::tp3_pair_room(q, q+1, q+2, 4, seq, nullptr, at.data(), true, false).sparse_slots);
    for (int i = 0; i < 4; ++i) {
        ++seq[i]; assert(plan().key_space() == old); --seq[i];
        ++snap[i]; assert(plan().key_space() == old); --snap[i];
        ++at[i]; assert(plan().key_space() == old); --at[i];
    }
    for (auto& rank : q) {
        auto reject = [&] { assert(plan().key_space() == old); rank = Qwen4{}; };
        rank.opt_.kv_format = Engine::KvFmt::kQ8_0; reject();
        rank.opt_.max_context = 8192; reject();
        rank.idx_top_k_ = 1024; reject();
        rank.blocks_[39].idx_block = 0; reject();
        rank.blocks_[3].idx_block = 8; reject();
        rank.ring = 1; reject(); rank.basin = true; reject(); rank.df2_ = true; reject();
        rank.at_ = false; reject(); rank.step_snap_ = false; reject(); rank.rec_n_ = 0; reject();
        rank.kv_rs_ = 64; reject(); rank.opt_.dump = true; reject();
    }
    // Compare each row with the actual pair's allocation. A dense slot keeps
    // both legacy keys, even when its peer is already selecting sparse blocks.
    for (int p = 0; p <= 4094; ++p) {
        for (int other : {1023, 2046, 2047, 2048, 2050, 2051, 4094}) {
            for (int i : {0, 2}) {
                at[i] = p; at[i+1] = p+1; at[2-i] = other; at[3-i] = other+1;
                const auto before = at;
                const auto key = plan();
                assert(at == before);
                for (int j : {0, 2}) {
                    q->pos_ = at[j];
                    const bool sparse = q->room(2) > q->idx_top_k_;
                    const int bucket = q->head_key(3, 2);
                    for (int r : {j, j+1}) {
                        q->pos_ = at[r];
                        assert(q->head_key(3, key.head_rows(r)) == (sparse ? bucket : q->head_key(3, 1)));
                        assert(q->head_key(0, key.head_rows(r)) == 0);
                    }
                }
            }
        }
    }
}
'''


class PairRoomTest(unittest.TestCase):
    def test_pair_sizing(self):
        with tempfile.TemporaryDirectory() as work:
            exe = Path(work) / 'pair'
            subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                            '-I', FEATURE / 'src', '-x', 'c++', '-', '-o', exe],
                           input=host_source() + CASES, text=True, check=True)
            subprocess.run([exe], check=True, cwd=work)


if __name__ == '__main__':
    unittest.main()
