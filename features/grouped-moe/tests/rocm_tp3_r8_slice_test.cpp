// Host-only. An optional directory supplies the three private PP recordings.
#include "rocm_tp3_r8_slice.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace tp3_r8;
using Offsets = std::array<int32_t, 257>;
constexpr uint32_t poison = 0xffc12345u;
static_assert(sizeof(Plan) == 1276 && tp3_capacity == 149 && capacity == 318);

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Guarded {
    uint32_t left = poison;
    Plan plan{};
    uint32_t right = poison;
    Guarded() {
        plan.count = poison;
        std::fill_n(plan.words, capacity, poison);
    }
    void guards() const {
        check(left == poison && right == poison && plan.count == poison, "out-of-range write");
    }
};

// Model the 256-thread scan separately from descriptor emission. Deliberately
// emit out of order: a thread cannot assume its predecessor has run.
Plan exercise(const Offsets& offsets, int n, int rem, int owner_stride, int emit_step) {
    Guarded g;
    auto& p = g.plan;
    const int cap = stride_capacity(owner_stride);
    std::array<uint32_t, 257> prefix{};
    for (int e = 0; e < 256; ++e) {
        const int c = offsets[e + 1] - offsets[e];
        prefix[e + 1] = prefix[e] + contribution(c);
        check(int(prefix[e + 1] & 65535) == offsets[e + 1], "scan changed original offsets");
    }
    for (int t = 0; t < 256; ++t) {
        const int e = (255 + t * emit_step) & 255;
        check(emit(p, e, prefix[e], prefix[e + 1] - prefix[e], cap), "legal bucket rejected");
    }
    g.guards();
    p.count = prefix.back() >> 16;
    check(p.count <= unsigned(max_tasks(n, rem, owner_stride)) &&
          valid(p, offsets.data(), n, rem, owner_stride), "invalid generated plan");
    for (unsigned i = p.count; i < capacity; ++i) check(p.words[i] == poison, "inactive task written");

    // Walk the original R8 groups. Verify the descriptor protocol independently
    // of encode/decode; the final short group must end at the same bucket edge.
    unsigned next = 0;
    for (int e = 0; e < 256; ++e) {
        const int end = offsets[e + 1];
        int pos = offsets[e];
        while (pos < end) {
            check(next < p.count, "lost bucket tail");
            const uint32_t word = p.words[next++];
            const Task task = decode(word);
            check(task.expert == e && task.start == pos &&
                  (owner_stride == 1 || e % owner_stride == rem), "wrong task location");
            check(task.end == std::min(pos + 128, end), "not a maximal 128-row slice");
            check(word == (unsigned(e) | (unsigned(pos) << 8) | (unsigned(task.end - pos - 1) << 21)),
                  "bad task layout");
            for (int j = task.start; j < task.end; j += 8) {
                check(j == pos && std::min(j + 8, task.end) == std::min(pos + 8, end), "R8 group split");
                pos = std::min(pos + 8, end);
            }
        }
    }
    check(next == p.count, "extra task");
    return p;
}

void synthetic(int n, int rem, int owner_stride) {
    Offsets off{};
    check(!exercise(off, n, rem, owner_stride, 255).count, "empty rank published work");
    const int lead = std::min(7, n);
    for (int raw_size : {0, 1, 4, 7, 8, 9, 127, 128, 129, n}) {
        const int size = std::min(raw_size, n);
        if (lead + size > n * 8) continue;
        // Force a non-aligned start even for 128-row chunks.
        for (int i = 1; i <= 256; ++i)
            off[i] = (i > rem ? lead : 0) + (i > rem + owner_stride ? size : 0);
        const auto p = exercise(off, n, rem, owner_stride, 255);
        check(p.count == unsigned((lead + 127) / 128) + unsigned((size + 127) / 128),
              "wrong task count at boundary");
    }
    // One slot per owned expert, then complete 128-slot increments. This is
    // attainable: assign consecutive occurrences to cyclic rows. No expert
    // appears twice in a row and every row has exactly eight distinct IDs.
    const int owned = owned_experts(rem, owner_stride);
    const int rr = 8 * n;
    if (rr >= owned && n >= 129) {
        const int extra = rr - owned;
        const int full_128 = extra / 128;
        const int rem_slots = extra % 128;
        for (int e = 0; e < 256; ++e) {
            int c = 0;
            if (owner_stride == 1 || e % owner_stride == rem) {
                const int ord = (owner_stride == 1) ? e : (e / owner_stride);
                c = 1 + (ord < full_128 ? 128 : 0);
                if (ord == owned - 1) c += rem_slots;
            }
            off[e + 1] = off[e] + c;
        }
        const auto p = exercise(off, n, rem, owner_stride, 73);
        check(off.back() == rr && p.count == unsigned(max_tasks(n, rem, owner_stride)),
              "worst-case task count");
        auto rejects = [&](const Plan& test, const Offsets& tab) {
            check(!valid(test, tab.data(), n, rem, owner_stride), "corrupt plan accepted");
        };
        for (uint32_t count : {0u, p.count - 1, p.count + 1, UINT32_MAX}) {
            auto bad = p;
            bad.count = count;
            rejects(bad, off);
        }
        for (unsigned idx : {0u, 1u, p.count - 1})
            for (unsigned bit = 0; bit < 32; ++bit) {
                auto bad = p;
                bad.words[idx] ^= 1u << bit;
                rejects(bad, off);
            }
        auto swapped = p;
        std::swap(swapped.words[0], swapped.words[1]);
        rejects(swapped, off);
        for (int i : {0, 1, 128, 255, 256}) {
            auto bad = off;
            ++bad[i];
            rejects(p, bad);
            bad[i] = -1;
            rejects(p, bad);
        }
        if (owner_stride == 3) {
            check(!valid(p, off.data(), n, (rem + 1) % 3, 3), "wrong rank accepted");
        }
    }
    Guarded g;
    const int cap = stride_capacity(owner_stride);
    check(!emit(g.plan, rem, unsigned(cap - 1) << 16, contribution(129), cap),
          "overflowing slice accepted");
    g.guards();
}

void read_words(std::ifstream& in, int32_t* dst, size_t count) {
    if (count) check(bool(in.read(reinterpret_cast<char*>(dst), count * sizeof(*dst))), "truncated record");
}

void recorded(const std::string& dir) {
    const uint16_t endian_probe = 1;
    check(*reinterpret_cast<const uint8_t*>(&endian_probe) == 1, "little-endian required");
    std::array<std::ifstream, 3> input;
    for (int rank = 0; rank < 3; ++rank) {
        input[rank].open(dir + "/pp" + std::to_string(rank) + ".bin", std::ios::binary);
        check(input[rank].is_open(), "missing PP input");
    }
    int total = 0;
    for (int j = 0; j < 160; ++j) {
        const int n = (j % 80 < 40) ? 1024 : 991;
        std::vector<int> owners(n * 8);
        for (int rank = 0; rank < 3; ++rank) {
            auto& in = input[rank];
            const int rem = (rank + 1) % 3;
            int32_t h[5];
            read_words(in, h, 5);
            check(h[0] == rank && h[1] == j / 80 && h[2] == j % 40 && h[3] == n && h[4] >= 0 && h[4] <= n * 8,
                  "bad PP header");
            std::vector<int32_t> ids(n * 8), tok(h[4]), place(h[4]);
            Offsets off{}, expected{};
            read_words(in, ids.data(), ids.size());
            read_words(in, off.data(), off.size());
            read_words(in, tok.data(), tok.size());
            read_words(in, place.data(), place.size());
            for (int i = 0; i < n * 8; ++i) {
                const int e = ids[i];
                if (e == -1) continue;
                check(e >= 0 && e < 256 && e % 3 == rem, "bad PP owner");
                for (int k = i - i % 8; k < i; ++k) check(ids[k] != e, "duplicate expert in row");
                ++owners[i];
                ++expected[e + 1];
            }
            for (int i = 1; i <= 256; ++i) expected[i] += expected[i - 1];
            check(off == expected && off.back() == h[4], "invalid PP offsets");
            std::vector<bool> visited(n * 8);
            for (int e = 0; e < 256; ++e)
                for (int i = off[e]; i < off[e + 1]; ++i) {
                    const int x = place[i];
                    check(x >= 0 && x < n * 8 && ids[x] == e && tok[i] == x / 8 && !visited[x], "bad gather/scatter");
                    visited[x] = true;
                }
            total += exercise(off, n, rem, 3, 73).count;
        }
        check(std::all_of(owners.begin(), owners.end(), [](int k) { return k == 1; }), "missing or duplicate owner");
    }
    for (auto& in : input) check(in.peek() == EOF && in.eof() && !in.bad(), "trailing data or read failure");
    std::printf("PASS: 480 rank tables, %d slices\n", total);
}
} // namespace

int main(int argc, char** argv) {
    try {
        check(argc <= 2, "usage: slice-test [DIR]");
        for (int n : {1, 7, 8, 9, 127, 128, 129, 513, 991, 1024}) {
            for (int rem = 0; rem < 3; ++rem) synthetic(n, rem, 3);
            synthetic(n, 0, 1);
        }
        if (argc == 2) recorded(argv[1]);
        std::puts("PASS: slice boundaries, R8 groups, rank ownership, capacity and corruption");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
