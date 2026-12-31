"""Replay both packed graph planners against live positions and captured SAW rooms."""

import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
MOE = ROOT / "features/grouped-moe/src/seams.cpp"
TQ = ROOT / "features/turboquant-kv/src"


def program():
    parser = runpy.run_path(str(Path(__file__).with_name("musa_wave_m10n3_drwb_and_ring4_test.py")))
    seams = parser["strip_cpp_comments"](MOE.read_text())
    engine = (ROOT / "third_party/upstream/engine/src/poly/engine.cpp").read_text()

    def fn(src, header):
        return "".join(parser["extract_named_block"](src, "^" + header + r"\s*\("))

    def stage(i):
        body = fn(seams, f"bool sym_pp_packed_mtp_stage{i}")
        return body[body.index("std::vector<int> wkey;"):body.index(f"auto* q4_{i}")]

    return (HOST + fn(engine, "int Engine::room") + fn(engine, "int Engine::room_key")
            + fn((TQ / "seams_cuda.cpp").read_text(), "void saw_rooms")
            + fn((TQ / "attention_overhaul.hip").read_text(), "__device__ __forceinline__ int64_t ov_visible")
            + (fn(seams, "void packed_graph_key") if "void packed_graph_key(" in seams else "")
            + REPLAY.replace("@STAGE0@", stage(0)).replace("@STAGE1@", stage(1)))


HOST = r'''
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>
#define __device__
#define __forceinline__ inline
struct Engine {
    struct Row { int seq; int64_t pos; float* snap; };
    struct { int max_context = 4096; } opt_;
    int lo_ = 2, hi_ = 5, epoch = 0;
    int64_t pos_ = 91;
    int room(int) const;
    int room_key(int) const;
    int head_key(int layer, int n) const {
        if (layer == 3 && epoch < 0) throw std::runtime_error("head");
        return layer == 3 ? room_key(n) + 32 * epoch : 0;
    }
};
namespace herd::turbo3 {
struct Turbo3SeqsRow { int keys{}, second_room{}, room_change{}; };
}
'''

REPLAY = r'''
struct Slot { int seq, pos, width; bool snap = true; };
using Key = std::vector<int>;
int main(int argc, char** argv) {
    const int gpu = argv[1][0] - '0';
    const int edge = argv[2][0] == '1' ? 1024 : 2048;
    const bool reverse = argv[3][0] == '1';
    Engine engine;
    std::map<Key, std::vector<int>> cache;
    auto submit = [&](int pos, bool hit, int variant = 0) {
        Slot slots[] = {{2, 77, 1}, {3, 108, 2}, {5, 96, 1}, {8, pos, 2}};
        if (variant == 1) slots[3].seq = 4;
        if (variant == 2) slots[3].snap = false;
        if (variant == 3) std::swap(slots[0].width, slots[1].width);
        engine.epoch = variant == 4 ? 1 : variant == 5 ? -1 : 0;
        constexpr int m = 4;
        int seqs[m], wlens[m], tot_rows = 0;
        float snaps[m];
        std::array<Engine::Row, 8> rows;
        std::vector<int> direct;
        for (int k = 0; k < m; ++k) {
            auto s = slots[k];
            seqs[k] = s.seq;
            wlens[k] = s.width;
            Engine view;
            view.pos_ = s.pos;
            herd::turbo3::Turbo3SeqsRow row{};
            saw_rooms(view, row, s.width);
            for (int j = 0; j < s.width; ++j) {
                rows[tot_rows++] = {s.seq, s.pos + j, s.snap && j == 0 && s.width == 2 ? &snaps[k] : nullptr};
                direct.push_back(row.second_room && j >= row.room_change ? row.second_room : row.keys);
            }
        }
        const bool whole_ok = true;
        auto key = [&]() -> Key {
            if (!gpu) { Engine* e0 = &engine; @STAGE0@ return wkey; }
            Engine* e1 = &engine; @STAGE1@ return wkey;
        };
        Key id;
        try { id = key(); }
        catch (const std::runtime_error&) { if (variant != 5) throw; return engine.pos_ == 91; }
        if (engine.pos_ != 91 || variant == 5) return false;
        // Only the position buffer changes on a hit. The graph retains its original room arguments.
        const auto [it, recorded] = cache.try_emplace(id, direct);
        for (int r = 0; r < tot_rows; ++r) {
            const int room = it->second.at(r);
            const auto visible = ov_visible(rows[r].pos, 1, room);
            if (visible != rows[r].pos + 1 || room != direct[r]) {
                std::fprintf(stderr, "row %d: visible %lld/%lld, captured room %d, direct %d\n",
                             r, (long long)visible, (long long)rows[r].pos + 1, room, direct[r]);
                return false;
            }
        }
        return recorded != hit;
    };
    if (!submit(edge - !reverse, false) || !submit(edge - reverse, false) ||
        !submit(edge + 10, true) || !submit(edge - 1, true)) return 1;
    for (int variant = 1; variant <= 5; ++variant)
        if (!submit(edge, false, variant)) return 10 + variant;
}
'''


class PackedRoomTest(unittest.TestCase):
    def test_packed_room_replay(self):
        with tempfile.TemporaryDirectory() as work:
            exe = Path(work) / "packed-room"
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-x", "c++", "-", "-o", exe],
                           input=program(), text=True, check=True, timeout=20)
            for gpu in (0, 1):
                for edge in (1024, 2048):
                    for reverse in (0, 1):
                        with self.subTest(gpu=gpu, edge=edge, reverse=reverse):
                            run = subprocess.run([exe, str(gpu), str(edge), str(reverse)],
                                                 capture_output=True, text=True, timeout=5)
                            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
