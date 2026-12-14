#!/usr/bin/env python3
"""Execute the U3 packed stream on the host. Register counts require MUSA ELF notes."""

import pathlib
import re
import subprocess
import tempfile
import unittest


SOURCE = pathlib.Path(__file__).resolve().parents[1] / "src/imma_u4_experts.hip"


def device_template(source, name):
    match = re.search(
        r"template\s*<[^>]+>\s*__device__\s+__forceinline__\s+void\s+"
        + re.escape(name)
        + r"\s*\(",
        source,
    )
    if match is None:
        raise AssertionError(f"missing device function: {name}")
    opening = source.index("{", match.end())
    depth = 1
    for end in range(opening + 1, len(source)):
        depth += (source[end] == "{") - (source[end] == "}")
        if depth == 0:
            return source[match.start():end + 1]
    raise AssertionError(f"unterminated device function: {name}")


PROBE = r'''
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <utility>

#define __device__
#define __forceinline__ inline

struct uint4;
static void record_load(const uint4* p);

struct alignas(16) uint4 {
    uint32_t x = 0, y = 0, z = 0, w = 0;
    uint4() = default;
    uint4(const uint4& v) { *this = v; }
    uint4& operator=(const uint4& v) {
        record_load(&v);
        x = v.x; y = v.y; z = v.z; w = v.w;
        return *this;
    }
};

static uint32_t __dp4a(uint32_t w, uint32_t x, uint32_t acc) {
    for (int b = 0; b < 32; b += 8) acc += ((w >> b) & 255u) * ((x >> b) & 255u);
    return acc;
}

@DP12@

// Perturb only valid data or offsets. The actual packed loads still execute.
enum class Fault { none, repeat_word, previous_activation_block };
struct Trace {
    const uint4* weights;
    std::size_t n_vectors;
    Fault fault;
    std::array<std::pair<std::size_t, std::size_t>, 3> reads{};
    std::array<int, 4> sites{};
    std::size_t n_reads = 0, n_calls = 0;
    uint32_t first_word = 0;
};
static Trace* trace = nullptr;

static void record_load(const uint4* p) {
    if (!trace) return;
    const auto offset = reinterpret_cast<std::uintptr_t>(p) - reinterpret_cast<std::uintptr_t>(trace->weights);
    if (offset >= trace->n_vectors * sizeof(uint4)) return;
    if (trace->n_reads == trace->reads.size()) throw std::runtime_error("extra packed-vector read");
    trace->reads[trace->n_reads++] = {offset / sizeof(uint4), trace->n_calls};
}

template <int R, int RowStride>
static void u3_dp12_u4_rN(uint32_t w0, uint32_t w1, uint32_t w2,
                          const uint32_t* sx, int xoff, int rem,
                          uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
                          int site = __builtin_LINE()) {
    if (trace->n_calls == trace->sites.size()) throw std::runtime_error("extra unpack stage");
    const auto stage = trace->n_calls++;
    trace->sites[stage] = site;
    if (stage == 0) trace->first_word = w0;
    if (trace->fault == Fault::repeat_word && stage == 1) w0 = trace->first_word;
    if (trace->fault == Fault::previous_activation_block && stage == 2) xoff -= 8;
    production_dp12<R, RowStride>(w0, w1, w2, sx, xoff, rem, a0, a1, a2, a3);
}

@STREAM@

using Words = std::array<uint32_t, 12>;
using Acc = std::array<uint32_t, 4>;

// Each byte lane is an independent 24-bit stream of eight 3-bit codes.
static uint32_t code_at(const Words& words, int word, int byte) {
    uint32_t code = 0;
    for (int bit = 0; bit < 3; ++bit) {
        const int stream_bit = 3 * (word % 8) + bit;
        const int index = 3 * (word / 8) + stream_bit / 8;
        code |= ((words[index] >> (8 * byte + stream_bit % 8)) & 1u) << bit;
    }
    return code;
}

template <int R, int RowStride>
static bool check(const Words& words, int rem, int base, std::size_t stride, bool one_site,
                  Fault fault = Fault::none) {
    std::array<uint4, 257> weights{};
    for (std::size_t i = 0; i < 3; ++i) {
        uint4& w = weights[i * stride];
        w.x = words[4 * i]; w.y = words[4 * i + 1]; w.z = words[4 * i + 2]; w.w = words[4 * i + 3];
    }
    std::array<uint32_t, 4 * RowStride> activation;
    for (std::size_t i = 0; i < activation.size(); ++i) {
        activation[i] = 0xff807f01u ^ (0x9e3779b9u * uint32_t(i));
    }
    Acc actual{0xfffffffbu, 0x7ffffffbu, 0x10203040u, 0xffffffffu};
    Acc expected = actual;
    for (int row = 0; row < rem; ++row) {
        for (int word = 0; word < 32; ++word) {
            for (int byte = 0; byte < 4; ++byte) {
                const uint32_t x = (activation[row * RowStride + base + word] >> (8 * byte)) & 255u;
                expected[row] += code_at(words, word, byte) * x;
            }
        }
    }
    Trace seen{weights.data(), weights.size(), fault};
    trace = &seen;
    u3_stream128_u4_rN<R, RowStride>(weights.data(), stride, activation.data(), base, rem,
                                     actual[0], actual[1], actual[2], actual[3]);
    trace = nullptr;

    const decltype(seen.reads) schedule{{{0, 0}, {stride, 0}, {2 * stride, 1}}};
    if (seen.n_reads != schedule.size() || seen.reads != schedule || seen.n_calls != 4) {
        throw std::runtime_error("packed vectors must be read once in two-deep order");
    }
    if (one_site) {
        for (int site : seen.sites) {
            if (site != seen.sites[0]) {
                std::cerr << "unpack dispatch sites:";
                for (int line : seen.sites) std::cerr << ' ' << line;
                std::cerr << '\n';
                throw std::runtime_error("expected one executed dp12 call site for all four stages");
            }
        }
    }
    return actual == expected;
}

static const Words boundary{
    0x80c0407fu, 0x8101fe55u, 0x7eaa0080u, 0xc13e8381u,
    0x0102aa55u, 0x7f80cc33u, 0xc37d1698u, 0x825a03ffu,
    0xa5817e01u, 0x7dffff40u, 0x83a57602u, 0xfe817f39u,
};

template <int R, int RowStride>
static void check_cases() {
    Words max_codes;
    max_codes.fill(0xffffffffu);
    for (const Words& words : {Words{}, max_codes, boundary}) {
        for (int rem = 1; rem <= R; ++rem) {
            for (int base : {0, 3, RowStride - 32}) {
                for (std::size_t stride : {1u, 128u}) {
                    if (!check<R, RowStride>(words, rem, base, stride, false)) {
                        std::cerr << "rows=" << R << " rem=" << rem << " row_stride=" << RowStride
                                  << " xoff=" << base << " weight_stride=" << stride << '\n';
                        throw std::runtime_error("packed dot or inactive accumulator differs from bit reference");
                    }
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    try {
        if (argc != 2) return 2;
        if (std::strcmp(argv[1], "schedule") == 0) {
            if (!check<2, 264>(boundary, 2, 3, 128, true)) return 1;
        } else if (std::strcmp(argv[1], "values") == 0) {
            check_cases<2, 130>(); check_cases<2, 264>(); check_cases<2, 512>();
            check_cases<4, 130>(); check_cases<4, 264>(); check_cases<4, 512>();
            for (Fault fault : {Fault::repeat_word, Fault::previous_activation_block}) {
                if (check<4, 512>(boundary, 4, 3, 128, false, fault)) {
                    throw std::runtime_error("independent bit reference missed a changed operand");
                }
            }
        } else {
            return 2;
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
'''


class U3PackedStreamTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = re.sub(r"//[^\n]*|/\*.*?\*/", "", SOURCE.read_text(encoding="utf-8"), flags=re.S)
        dp = device_template(source, "u3_dp12_u4_rN").replace("u3_dp12_u4_rN(", "production_dp12(", 1)
        stream = device_template(source, "u3_stream128_u4_rN")
        probe = PROBE.replace("@DP12@", dp).replace("@STREAM@", stream)
        # The empty asm stays empty. Use the host compiler's general register class.
        probe = probe.replace('"+R"', '"+r"')
        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.exe = pathlib.Path(work.name) / "u3-packed-stream"
        build = subprocess.run(
            ["c++", "-std=c++17", "-O2", "-x", "c++", "-", "-o", str(cls.exe)],
            input=probe, capture_output=True, text=True, timeout=20,
        )
        if build.returncode != 0:
            raise AssertionError(build.stderr)

    def run_probe(self, case):
        run = subprocess.run([self.exe, case], capture_output=True, text=True, timeout=5)
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_packed_dot_and_inactive_rows_match_the_bit_reference(self):
        self.run_probe("values")

    def test_four_stages_share_one_unpack_dispatch_site(self):
        self.run_probe("schedule")


if __name__ == "__main__":
    unittest.main()
