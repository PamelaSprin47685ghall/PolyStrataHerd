#!/usr/bin/env python3
"""Execute the raw-FP16 GDN recurrence and epilogue on a host CTA.

The host models FP16 conversion and 32-lane shuffles. It checks outputs, state
writes, and source-level K/Q load order, not MUSA instruction scheduling.
"""

import hashlib
import importlib
import json
import os
import pathlib
import re
import subprocess
import tempfile
import unittest


N6_NAME = "musa_wave_n6_gdn_seqs4_exact_sum_test"
N6 = (importlib.import_module(f".{N6_NAME}", __package__) if __package__
      else importlib.import_module(N6_NAME))
GDN = N6.GDN
Q8 = N6.ROOT / "third_party/upstream/engine/include/strata/kernels/q8_1_finite.hpp"
KERNEL = "leap_q4_gdn_raw_fp16_head32_512_musa_kernel"
BODY = "leap_q4_gdn_raw_fp16_head32_512_musa_body"
FIXED_ENV = "HERD_MUSA_GDN_FP16_FIXED"
STATE_ONLY = "leap_q4_gdn_raw_fp16_state_only_rN"


def between(text, first, last):
    start = text.index(first)
    return text[start:text.index(last, start)]


def function(src, name, *, template=False):
    match = re.search(r"\b" + name + r"\s*\(", src)
    if match is None:
        raise AssertionError(f"missing production definition: {name}")
    start = src.rfind("\n", 0, match.start()) + 1
    if template:
        declaration = src.rfind("template <", 0, start)
        if declaration < 0 or re.search(r"[;{}]", src[declaration:start]):
            raise AssertionError(f"missing production template: {name}")
        start = declaration
    opening = src.index("{", match.end())
    return src[start:N6.closing_brace(src, opening)]


def scheduler_source():
    probe = N6.PROBE
    lanes = between(probe, "enum class Wait", "struct Cell")
    exchange = (between(probe, "static void pause(", "static void __syncthreads(")
                + between(probe, "static float __shfl_xor_sync(", "static float host_rsqrtf("))
    scheduler = between(probe, "static bool all_waiting(", "static float squared_norm(")
    scheduler = re.sub(r"\n\s*\+\+cta\.phase;\s*if \(cta\.fault == Fault::alias_head_norms.*?\n\s*\}",
                       "", scheduler, count=1, flags=re.S)
    scheduler = re.sub(r"const int mask = cta\.fault == Fault::reverse_tree.*?;",
                       "const int mask = off;", scheduler, count=1, flags=re.S)
    return lanes, exchange, scheduler


def production_source():
    src = re.sub(r"//[^\n]*|/\*.*?\*/", "", GDN.read_text(encoding="utf-8"), flags=re.S)
    names = ("leap_ds_swizzle_xor32_u32", "leap_shfl_xor32", "leap_shfl_xor32_u64",
             "dev_sigmoid", "dev_output_gate", "musa_fold_sum128_lane",
             "leap_snap_hit", "leap_snap_off", "leap_snap_of",
             "raw_fp16_dot8_decay", "raw_fp16_update8_dotq", BODY, KERNEL)
    update = "raw_fp16_update8_dotq"
    definitions = {name: function(src, name, template=name in (BODY, KERNEL)) for name in names}
    observed = re.sub(r"\b([kq]4)\[([01])\]",
                      lambda m: f"operand_load({m[1]}, {m[2]}, {'true' if m[1] == 'k4' else 'false'})",
                      definitions[update])
    definitions[update] = observed.replace("__half22float2(", "qk_unpack(").replace("__floats2half2_rn(", "qk_pack(")
    production = "\n".join(definitions.values())
    # Add host access observation and one isolated fault at a time. Fault::none
    # executes the same expressions, with the same indices, as the device code.
    production, gate_row_hits = re.subn(
        r"z_p\x5b([^;\n]+)\+\s*(?:uint32_t\s*\(\s*tid\s*\)|tid)\x5d",
        r"z_p[\1+ uint32_t(fault == Fault::gate_row ? row : tid)]",
        production,
    )
    if gate_row_hits < 1:
        raise AssertionError("could not inject the gate_row fault mutant")
    production = production.replace("fmaf(delta, ka.x, f0)",
                                    "fmaf(delta, fault == Fault::half ? k4[1].x : ka.x, f0)")
    production = production.replace("fmaf(n0, qa.x, o_acc)",
                                    "fmaf(fault == Fault::rounded ? float(__half(n0)) : n0, qa.x, o_acc)")
    production = production.replace("((snaps >> row) & 1u)",
                                    "(fault == Fault::snap_mask ? snaps != 0u : ((snaps >> row) & 1u))")
    production = production.replace("sp[12 + g] = s3;",
                                    "sp[12 + ((fault == Fault::state && active->rows > 1) ? (g ^ 1) : g)] = s3;")
    return re.sub(r"\bsp\[([^\]\n]+)\] = (s[0-3]);", r"store_state(sp + (\1), \2);", production)


def dispatch_source():
    src = GDN.read_text(encoding="utf-8")
    fixed = function(src, "musa_gdn_fp16_fixed_rows_enabled")
    # Loose-env mutant: treat any non-"0" value (incl. junk like "10") as
    # enabled. Pre-strictness source was `!value || value[0]=='1' && value[1]=='\0'`
    # so loosening the NUL check to true reproduced it; the strict source now
    # aborts on junk before returning, so inject at the return instead: force
    # `true` unless the value is exactly "0". Fault::loose_env means "env is
    # junk" in the witness (dispatch-loose always passes "10"), so the mutant
    # must claim enabled under that fault and keep production otherwise.
    replaced = 0
    for pat, repl in (
        (r"\b\w+\[1\]\s*==\s*'\\0'", r"(fault == Fault::loose_env || \g<0>)"),
        (r"if \(value\[0\] == '0' && value\[1\] == '\\0'\) return false;",
         r"if (fault == Fault::loose_env) return true; if (value[0] == '0' && value[1] == '\\0') return false;"),
    ):
        fixed, n = re.subn(pat, repl, fixed)
        replaced += n
    if replaced < 1:
        raise AssertionError("could not inject the loose FIXED flag mutant")
    extra = [function(src, "musa_gdn_fp16_fixed_rows_r8_enabled")] if "musa_gdn_fp16_fixed_rows_r8_enabled" in src else []
    definitions = "\n".join([fixed] + extra + [function(src, name) for name in (
        STATE_ONLY, "leap_q4_gdn_raw_fp16_state_only_r1",
    )])
    # Record the launch configuration and forward every production argument unchanged.
    return re.sub(rf"\b{KERNEL}\s*<([^>]+)>\s*<<<([^>]+)>>>\s*\(",
                  r"record_launch<\1>(\2, ", definitions)


PROBE = r'''
#include <ucontext.h>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static
#define __launch_bounds__(...)

constexpr int kHeadDim = 128;
constexpr int kThreads = 512;
constexpr int kWarp = 32;
constexpr int kHeads = 4, kKeys = 2, kHead = 3;
constexpr int kRow = (2 * kKeys + kHeads) * kHeadDim;
constexpr int kOut = kHeads * kHeadDim;
constexpr int kZStride = kOut + 16;
constexpr int kFloats = kHeadDim * kHeadDim / 2;
constexpr int kRawFp16HeadFloats = kFloats;
constexpr int kSnapStride = kHeads * kFloats + 16;
constexpr int kRecords = 5;
constexpr float kEps = 0x1p-20f;

using std::fmaf;
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct alignas(16) float4 { float x, y, z, w; };
struct float2 { float x, y; };
using __half = _Float16;
struct __half2 { __half lo, hi; };
using half2 = __half2;
static __half __float2half(float v) { return static_cast<__half>(v); }
static uint16_t __half_as_ushort(__half v) {
    uint16_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}
static __half2 make_half2(__half a, __half b) { return {a, b}; }
static __half2 __floats2half2_rn(float a, float b) {
    return make_half2(__float2half(a), __float2half(b));
}
static float2 __half22float2(__half2 v) { return {float(v.lo), float(v.hi)}; }
static int __popc(unsigned x) { return __builtin_popcount(x); }
static float host_rsqrtf(float x) { return 1.0f / std::sqrt(x); }
#define rsqrtf host_rsqrtf

struct { unsigned x, y; } threadIdx{}, blockIdx{};
struct SeqBatch {
    int n = 0;
    int first[32]{}, rows[32]{};
    float* state[32]{}, *snap[32]{};
};
struct alignas(4) LeapQ8Block { uint16_t d, s; int8_t qs[32]; };
static_assert(sizeof(LeapQ8Block) == 36);
@Q8@
@LANES@

enum class Fault { none, state, half, snap_mask, gate_row, rounded, loose_env };
static Fault fault;
enum class QkOrder { ignored, halves };
enum class QkEvent { k0, k1, q0, q1, unpack, pack };
constexpr int kQkEvents = 12;
struct Cta {
    std::function<void()> run;
    int rows;
    QkOrder qk_order;
    int qk_events = 0;
    int state_writes = 0;
    std::unique_ptr<Lane[]> lanes{new Lane[kThreads]};
    ucontext_t host{};
    std::exception_ptr error;
    int tid = 0;
};
static Cta* active;
static void store_state(uint4* dst, uint4 value) {
    ++active->state_writes;
    *dst = value;
}
// A lane never yields inside update8. Check every load and conversion, not only the first lane.
static void observe_qk(QkEvent event) {
    if (active->qk_order == QkOrder::ignored) return;
    const int step = active->qk_events++ % kQkEvents;
    using E = QkEvent;
    constexpr E halves[] = {E::k0, E::q0, E::unpack, E::pack, E::unpack, E::pack,
                            E::k1, E::q1, E::unpack, E::pack, E::unpack, E::pack};
    if (event != halves[step]) throw std::runtime_error("default Q/K must consume the low half before the high half");
}
static float4 operand_load(const float4* base, int half, bool is_key) {
    observe_qk(is_key ? (half == 0 ? QkEvent::k0 : QkEvent::k1)
                      : (half == 0 ? QkEvent::q0 : QkEvent::q1));
    return base[half];
}
static float2 qk_unpack(__half2 value) {
    observe_qk(QkEvent::unpack);
    return __half22float2(value);
}
static __half2 qk_pack(float a, float b) {
    observe_qk(QkEvent::pack);
    return __floats2half2_rn(a, b);
}
@EXCHANGE@
static void __syncthreads() { pause(Wait::block); }
// Host shims for the live helpers extracted ahead of the production block: 32-lane xor
// shuffle (only width the extracted bodies request) and the ds_swizzle
// builtin they reference. Semantics must match the live warp exchange; the
// mask half is decoded either way below.
static unsigned long long __shfl_xor(unsigned long long v, int off, int width) {
    if (width != 32) throw std::runtime_error("invalid warp exchange");
    uint32_t bits[2] = {static_cast<uint32_t>(v), static_cast<uint32_t>(v >> 32)};
    float fbits[2];
    std::memcpy(fbits, bits, sizeof(fbits));
    const float lo = __shfl_xor_sync(0xffffffffu, fbits[0], off);
    const float hi = __shfl_xor_sync(0xffffffffu, fbits[1], off);
    uint32_t obits[2];
    std::memcpy(obits, &lo, sizeof(obits[0]));
    std::memcpy(obits + 1, &hi, sizeof(obits[0]));
    return (static_cast<unsigned long long>(obits[1]) << 32) | obits[0];
}
static float __shfl_xor(float v, int off, int width) {
    if (width != 32) throw std::runtime_error("invalid warp exchange");
    return __shfl_xor_sync(0xffffffffu, v, off);
}
static uint32_t __shfl_xor(uint32_t v, int off, int width) {
    if (width != 32) throw std::runtime_error("invalid warp exchange");
    float fb;
    std::memcpy(&fb, &v, sizeof(fb));
    const float r = __shfl_xor_sync(0xffffffffu, fb, off);
    uint32_t out;
    std::memcpy(&out, &r, sizeof(out));
    return out;
}
#define __builtin_amdgcn_ds_swizzle(u, enc) __shfl_xor((uint32_t)(u), (int)((enc) >> 10), 32)
@PRODUCTION@

static void enter_lane() {
    try {
        threadIdx.x = unsigned(active->tid);
        active->run();
    } catch (...) {
        active->error = std::current_exception();
    }
    active->lanes[active->tid].wait = Wait::done;
}
@SCHEDULER@

// A bitwise oracle uses logical V rows and key positions, not packed lane loads.
using Row = std::array<float, kHeadDim>;
struct Data {
    std::vector<float> qkv = std::vector<float>(kRecords * kRow);
    std::array<float, kRecords * kHeads> decay{}, share{};
    std::array<float, kRecords * kZStride> z{};
    Row norm{};
};
struct Result {
    std::vector<float> state = std::vector<float>(kHeads * kFloats + 16, -99.0f);
    std::vector<float> snap = std::vector<float>(3 * kSnapStride + 16, -888.0f);
    std::vector<float> out = std::vector<float>(kRecords * kOut + 16, -777.0f);
    std::vector<LeapQ8Block> q8 = std::vector<LeapQ8Block>(kRecords * kOut / 32 + 1);
    Result() { std::memset(q8.data(), 0xa5, q8.size() * sizeof(LeapQ8Block)); }
};

enum class Norm { external, rsqrt, exact };
struct Case {
    const char* name;
    int rows;
    Norm norm;
    bool q8, sigmoid;
    unsigned snaps;
    bool seq, body, scaled;
};
constexpr Case cases[] = {
    {"external/one/no-snap",      1, Norm::external, false, false, 0, false, false, false},
    {"rsqrt/two/dense-mask",      2, Norm::rsqrt,    true,  true,  3, false, false, false},
    {"rsqrt/three/sparse-mask",   3, Norm::rsqrt,    false, false, 5, false, false, true},
    {"external/three/first-only", 3, Norm::external, true,  false, 1, false, false, false},
    {"seq1/offset/snap-and-q8",   2, Norm::external, true,  true,  1, true,  false, false},
    {"seq1/offset/no-snap",       1, Norm::external, false, false, 0, true,  false, false},
    {"body/external/dense-mask",  2, Norm::external, false, true,  3, false, true,  false},
    {"body/exact/sparse-mask",    3, Norm::exact,    true,  false, 5, false, true,  true},
    {"body/exact/one",            1, Norm::exact,    false, true,  1, false, true,  false},
};

static float value(int i, int salt) {
    return std::ldexp(float((i * 73 + salt * 37 + i / 13) % 211 - 105), -8);
}
static void init(const Case& c, Data& x, Result& image) {
    for (std::size_t i = 0; i < x.qkv.size(); ++i) x.qkv[i] = value(int(i), 3);
    for (int i = 0; i < kRecords * kHeads; ++i) {
        x.decay[i] = 0.625f + float(i % 5) * 0.03125f;
        x.share[i] = 0.125f + float(i % 7) * 0.015625f;
    }
    for (int i = 0; i < kRecords * kZStride; ++i) {
        x.z[i] = i % 23 == 0 ? 96.0f : i % 19 == 0 ? -96.0f : value(i, 11) * 9.0f;
    }
    for (int i = 0; i < kHeadDim; ++i) x.norm[i] = i >= 96 ? 0.0f : 1.0f + value(i, 5);
    if (c.scaled) {
        float* q = x.qkv.data() + kRow + (kHead % kKeys) * kHeadDim;
        for (int i = 0; i < kHeadDim; ++i) {
            q[i] = std::ldexp(value(i, 13), 55);
            q[kKeys * kHeadDim + i] = std::ldexp(value(i, 31), -72);
        }
        x.norm[3] = 0x1p-120f;
    }
    auto* bits = reinterpret_cast<unsigned char*>(image.state.data() + kHead * kFloats);
    for (int i = 0; i < kHeadDim * kHeadDim; ++i) {
        const __half h = static_cast<__half>(i % 41 == 0 ? std::ldexp(1.0f, -23) : value(i, 2));
        std::memcpy(bits + i * sizeof(h), &h, sizeof(h));
    }
}

template <class T>
static void equal_bytes(const std::vector<T>& got, const std::vector<T>& want, const char* what) {
    if (got.size() != want.size() || std::memcmp(got.data(), want.data(), got.size() * sizeof(T)))
        throw std::runtime_error(what);
}
static float sum(float* data, int n, std::initializer_list<int> offsets) {
    int mask = 0;
    for (int off : offsets) {
        mask |= off;
        for (int i = 0; i < n; ++i) if (!(i & mask)) data[i] += data[i | off];
    }
    return data[0];
}
static float warp_sum(float* x) { return sum(x, 32, {16, 8, 4, 2, 1}); }
static float squares(const Row& input, bool exact) {
    Row x;
    for (int i = 0; i < kHeadDim; ++i) x[i] = input[i] * input[i];
    if (exact) return sum(x.data(), kHeadDim, {16, 32, 64, 1, 2, 4, 8});
    const float a = warp_sum(x.data()), b = warp_sum(x.data() + 32);
    const float c = warp_sum(x.data() + 64), d = warp_sum(x.data() + 96);
    return (a + b) + (c + d);
}
static void normalize(Row& x, Norm mode, bool query) {
    if (mode == Norm::external) return;
    const float root = std::sqrt(squares(x, mode == Norm::exact) + kEps);
    for (float& v : x) {
        v = mode == Norm::exact ? v / root : v * (1.0f / root);
        if (query) v *= 1.0f / std::sqrt(float(kHeadDim));
    }
}
static uint16_t half_bits(float f) {
    const __half h = static_cast<__half>(std::clamp(f, -65504.0f, 65504.0f));
    uint16_t u;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}
static void quantize(const float* row, LeapQ8Block* out) {
    for (int base = 0; base < kHeadDim; base += 32, ++out) {
        float am = 0.0f;
        float part[32];
        for (int i = 0; i < 32; ++i) {
            part[i] = row[base + i];
            am = std::max(am, std::abs(part[i]));
        }
        const float sc = std::min(am / 127.0f, 65504.0f);
        out->d = half_bits(sc);
        out->s = half_bits(warp_sum(part));
        for (int i = 0; i < 32; ++i) {
            out->qs[i] = am == 0.0f ? 0 : int8_t(std::clamp(std::round(row[base + i] / sc), -127.0f, 127.0f));
        }
    }
}

static void reference(const Case& c, const Data& x, Result& want,
                      int first) {
    auto* packed = want.state.data() + kHead * kFloats;
    std::array<__half, kHeadDim * kHeadDim> state;
    std::memcpy(state.data(), packed, sizeof(state));
    int next_snap = 0;
    for (int t = 0; t < c.rows; ++t) {
        const int record = first + t;
        const float* qkv = x.qkv.data() + record * kRow;
        Row q, k, o;
        const int kh = kHead % kKeys;
        std::copy_n(qkv + kh * kHeadDim, kHeadDim, q.begin());
        std::copy_n(qkv + (kKeys + kh) * kHeadDim, kHeadDim, k.begin());
        normalize(q, c.norm, true);
        normalize(k, c.norm, false);
        const float dc = x.decay[record * kHeads + kHead], beta = x.share[record * kHeads + kHead];
        const float* v = qkv + (2 * kKeys + kHead) * kHeadDim;
        for (int r = 0; r < kHeadDim; ++r) {
            auto* old = state.data() + r * kHeadDim;
            float p[4], dots[4]{};
            for (int lane = 0; lane < 4; ++lane) {
                float group[4];
                for (int seg = 0; seg < 4; ++seg) {
                    const int j = seg * 32 + lane * 8;
                    group[seg] = (float(old[j]) * dc) * k[j];
                    for (int i = j + 1; i < j + 8; ++i)
                        group[seg] = std::fma(float(old[i]) * dc, k[i], group[seg]);
                }
                p[lane] = ((group[0] + group[1]) + group[2]) + group[3];
            }
            const float delta = (v[r] - ((p[0] + p[1]) + (p[2] + p[3]))) * beta;
            for (int j = 0; j < kHeadDim; ++j) {
                const float f = std::fma(delta, k[j], float(old[j]) * dc);
                old[j] = static_cast<__half>(f);
                const int lane = (j / 8) % 4;
                dots[lane] = std::fma(f, q[j], dots[lane]);
            }
            o[r] = (dots[0] + dots[1]) + (dots[2] + dots[3]);
        }
        if ((c.snaps >> t) & 1u) {
            std::memcpy(want.snap.data() + next_snap * kSnapStride + kHead * kFloats, state.data(), sizeof(state));
            ++next_snap;
        }
        const float inv = 1.0f / std::sqrt(squares(o, false) / float(kHeadDim) + kEps);
        const std::size_t out = record * kOut + kHead * kHeadDim;
        for (int r = 0; r < kHeadDim; ++r) {
            const float z = x.z[record * kZStride + kHead * kHeadDim + r];
            const float sigmoid = 1.0f / (1.0f + std::exp(-z));
            want.out[out + r] = ((o[r] * inv) * x.norm[r]) * (c.sigmoid ? sigmoid : z * sigmoid);
        }
        if (c.q8) quantize(want.out.data() + out, want.q8.data() + out / 32);
    }
    std::memcpy(packed, state.data(), sizeof(state));
}

struct Unwritable {
    const std::size_t size = std::size_t(sysconf(_SC_PAGESIZE));
    void* page = mmap(nullptr, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    Unwritable() { if (page == MAP_FAILED) throw std::runtime_error("cannot create guard page"); }
    ~Unwritable() { munmap(page, size); }
};

// The fixed path must not read the first unavailable record, even if rows_in is too large.
struct GuardedQkv {
    void* mapping;
    std::size_t bytes;
    const float* data;

    GuardedQkv(const float* src, int rows) {
        const auto page = std::size_t(sysconf(_SC_PAGESIZE));
        const auto payload = std::size_t(rows) * kRow * sizeof(float);
        const auto writable = (payload + page - 1) / page * page;
        bytes = writable + page;
        mapping = mmap(nullptr, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mapping == MAP_FAILED) throw std::runtime_error("cannot create guarded QKV");
        if (mprotect(mapping, writable, PROT_READ | PROT_WRITE) != 0) {
            munmap(mapping, bytes);
            throw std::runtime_error("cannot map valid QKV records");
        }
        auto* begin = static_cast<char*>(mapping) + writable - payload;
        std::memcpy(begin, src, payload);
        data = reinterpret_cast<const float*>(begin);
    }
    GuardedQkv(const GuardedQkv&) = delete;
    ~GuardedQkv() { munmap(mapping, bytes); }
};

template <int FixedRows = 0>
static void check_case(const Case& c, const Data& x, Result& got, QkOrder order = QkOrder::ignored) {
    const int first = c.seq ? 1 : 0;
    Result want = got;
    reference(c, x, want, first);
    Unwritable guard;
    std::optional<GuardedQkv> bounded;
    const float* qkv = x.qkv.data();
    if constexpr (FixedRows != 0) qkv = bounded.emplace(qkv, c.rows).data;
    void* q8 = c.q8 ? static_cast<void*>(got.q8.data()) : guard.page;
    float* snap = c.snaps ? got.snap.data() : nullptr;
    SeqBatch seqs;
    if (c.seq) {
        seqs.n = 2;
        seqs.first[1] = first;
        seqs.rows[1] = c.rows;
        seqs.state[0] = static_cast<float*>(guard.page);
        seqs.state[1] = got.state.data();
        seqs.snap[1] = snap;
    }
    blockIdx = {kHead, unsigned(c.seq ? 1 : 0)};
    auto run = [&](auto write) {
        constexpr bool w = decltype(write)::value;
        if (c.body) {
            auto invoke = [&](auto use_exact) {
                constexpr bool exact = decltype(use_exact)::value;
                leap_q4_gdn_raw_fp16_head32_512_musa_body<exact, w, exact>(
                    x.qkv.data(), x.decay.data(), x.share.data(), got.state.data() + kHead * kFloats,
                    got.out.data(), x.z.data(), kZStride, x.norm.data(), q8,
                    kHead, kKeys, kHeads, c.rows, kEps, c.sigmoid,
                    snap, kSnapStride, c.snaps);
            };
            if (c.norm == Norm::exact) invoke(std::true_type{});
            else invoke(std::false_type{});
        } else {
            auto invoke = [&](auto seq, auto qk) {
                leap_q4_gdn_raw_fp16_head32_512_musa_kernel<decltype(seq)::value, decltype(qk)::value,
                                                          w, FixedRows>(
                    qkv, x.decay.data(), x.share.data(), got.state.data(), seqs, got.out.data(),
                    x.z.data(), kZStride, x.norm.data(), q8, kKeys, kHeads, FixedRows ? 99 : c.rows, kEps,
                    c.sigmoid, snap, kSnapStride, c.snaps);
            };
            if constexpr (FixedRows != 0) invoke(std::false_type{}, std::true_type{});
            else if (c.seq) invoke(std::true_type{}, std::false_type{});
            else if (c.norm == Norm::rsqrt) invoke(std::false_type{}, std::true_type{});
            else invoke(std::false_type{}, std::false_type{});
        }
    };
    Cta cta{[&] {
        if constexpr (FixedRows != 0) run(std::false_type{});
        else if (c.q8) run(std::true_type{});
        else run(std::false_type{});
    }, c.rows, order};
    simulate(cta);
    if (order != QkOrder::ignored && cta.qk_events != c.rows * kThreads * 4 * kQkEvents)
        throw std::runtime_error("wrong Q/K load and conversion count");
    if (cta.state_writes != 4 * kThreads) throw std::runtime_error("expected one final state write per state vector");
    equal_bytes(got.state, want.state, "FP16 state bytes");
    equal_bytes(got.snap, want.snap, "snapshot bytes");
    equal_bytes(got.out, want.out, "FP32 output bits");
    equal_bytes(got.q8, want.q8, "Q8_1 bytes");
}

static void verify(const Case& c, bool inspect_qk_order) {
    Data x;
    Result got;
    init(c, x, got);
    check_case(c, x, got, inspect_qk_order ? QkOrder::halves : QkOrder::ignored);
}

template <int Rows>
static void verify_scheduled(bool sigmoid, unsigned snaps) {
    const Case c{"fixed", Rows, Norm::rsqrt, false, sigmoid, snaps, false, false, true};
    Data x;
    Result got;
    init(c, x, got);
    check_case<Rows>(c, x, got, QkOrder::ignored);
    if constexpr (Rows == 2) {
        if (snaps == 1) {
            Result restored;
            // Commit row 0 only, then use a new row instead of the rejected row 1.
            std::copy_n(got.snap.data() + kHead * kFloats, kFloats, restored.state.data() + kHead * kFloats);
            std::copy_n(x.qkv.data() + 2 * kRow, kRow, x.qkv.data());
            std::copy_n(x.decay.data() + 2 * kHeads, kHeads, x.decay.data());
            std::copy_n(x.share.data() + 2 * kHeads, kHeads, x.share.data());
            std::copy_n(x.z.data() + 2 * kZStride, kZStride, x.z.data());
            Case continuation = c;
            continuation.rows = 1;
            continuation.snaps = 0;
            check_case<1>(continuation, x, restored, QkOrder::ignored);
        }
    }
}

using hipStream_t = void*;
static hipStream_t as_stream(void* stream) { return stream; }
static void require_arg(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct DispatchCase {
    int rows;
    bool write_q8, has_snap, fixed_enabled;
    std::array<float, kRow + kOut> gate{};
    float qkv, alpha, beta, state, norm, out, q8, snap;
    int launches = 0, status_reads = 0, status_checks = 0;
    void* q8_target() { return write_q8 ? &q8 : nullptr; }
    float* snapshot() { return has_snap ? &snap : nullptr; }
};
static DispatchCase* dispatch;

static int hipGetLastError() {
    require_arg(dispatch->launches == 1 && dispatch->status_reads++ == 0, "status read without exactly one launch");
    return 0;
}
static void check_hip(int rc, const char*) {
    require_arg(rc == 0 && dispatch->status_reads == 1 && dispatch->status_checks++ == 0, "incorrect launch status check");
}

template <bool Seqs, bool InlineL2, bool WriteQ8, int FixedRows = 0, bool WritePh128 = false>
static void record_launch(int grid, int block, int shared, hipStream_t stream,
                          const float* qkv, const float* alpha, const float* beta, float* state,
                          SeqBatch seqs, float* out, const float* z, std::size_t z_stride,
                          const float* norm, void* q8, int k_heads, int v_heads, int rows,
                          float eps, bool sigmoid, float* snap, std::size_t snap_stride, unsigned mask) {
    auto& d = *dispatch;
    const int fixed = d.fixed_enabled && !d.write_q8 && d.rows <= 4 ? d.rows : 0;
    require_arg(!Seqs && InlineL2 && WriteQ8 == d.write_q8 && FixedRows == fixed && !WritePh128, "wrong GDN specialization");
    require_arg(d.launches++ == 0 && grid == kHeads && block == 512 && shared == 0 && stream == &d,
                "wrong GDN launch configuration");
    require_arg(rows == d.rows && k_heads == kKeys && v_heads == kHeads && !seqs.n && eps == kEps && sigmoid,
                "wrong GDN recurrence arguments");
    require_arg(qkv == &d.qkv && alpha == &d.alpha && beta == &d.beta && state == &d.state && out == &d.out &&
                z == d.gate.data() + kRow && z_stride == kRow + kOut && norm == &d.norm && q8 == d.q8_target(),
                "wrong GDN input or output buffer");
    require_arg(snap == d.snapshot() && snap_stride == kSnapStride && mask == (d.has_snap ? 3u : 0u),
                "wrong GDN snapshot arguments");
}
@DISPATCH@

static void verify_dispatch(bool fixed) {
    for (bool wrapper : {false, true}) {
        for (int rows = 1; rows <= (wrapper ? 1 : 4); ++rows) {
            for (bool q8 : {false, true}) for (bool snap : {false, true}) {
                DispatchCase d{rows, q8, snap, fixed};
                dispatch = &d;
                if (wrapper) {
                    leap_q4_gdn_raw_fp16_state_only_r1(d.gate.data(), &d.qkv, &d.alpha, &d.beta,
                        &d.state, &d.norm, &d.out, d.q8_target(), kHeadDim, kHeads, kKeys,
                        kEps, &d, d.snapshot(), kSnapStride, 3u, true, false);
                } else {
                    leap_q4_gdn_raw_fp16_state_only_rN(d.gate.data(), &d.qkv, &d.alpha, &d.beta,
                        &d.state, &d.norm, &d.out, d.q8_target(), kHeadDim, kHeads, kKeys, rows,
                        kEps, &d, d.snapshot(), kSnapStride, 3u, true, false);
                }
                require_arg(d.launches == 1 && d.status_checks == 1, "missing GDN launch or result check");
            }
        }
    }
}

int main(int argc, char** argv) {
    const std::string_view mode = argc > 1 ? argv[1] : "values";
    const Case* current = nullptr;
    const auto run = [&](const Case& c, bool inspect_qk_order = false) {
        current = &c;
        verify(c, inspect_qk_order);
    };
    try {
        if (mode == "values") for (const auto& c : cases) run(c);
        else if (mode == "reads") { run(cases[2], true); run(cases[7], true); }
        else if (mode == "state") { fault = Fault::state; run(cases[1]); }
        else if (mode == "half") { fault = Fault::half; run(cases[1]); }
        else if (mode == "snap_mask") { fault = Fault::snap_mask; run(cases[3]); }
        else if (mode == "gate_row") { fault = Fault::gate_row; run(cases[1]); }
        else if (mode == "fixed1" || mode == "fixed2") {
            if (argc != 4) return 2;
            const bool sigmoid = std::string_view(argv[2]) == "1";
            const auto snaps = unsigned(argv[3][0] - '0');
            if (mode == "fixed1") verify_scheduled<1>(sigmoid, snaps);
            else verify_scheduled<2>(sigmoid, snaps);
        }
        else if (mode == "rounded") { fault = Fault::rounded; verify_scheduled<2>(false, 0); }
        else if (mode == "dispatch" || mode == "dispatch-loose") {
            if (argc != 3) return 2;
            if (mode == "dispatch-loose") fault = Fault::loose_env;
            verify_dispatch(std::string_view(argv[2]) == "1");
        }
        else return 2;
    } catch (const std::exception& e) {
        std::cerr << (current ? std::string_view(current->name) : mode) << ": " << e.what() << '\n';
        return 1;
    }
}
'''


class GdnFp16LivenessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        root = pathlib.Path(work.name)
        cls.probe = root / "probe"
        lanes, exchange, scheduler = scheduler_source()
        q8 = Q8.read_text(encoding="utf-8").replace("#include <cuda_fp16.h>", "").replace("#pragma once", "")
        cls.source = (PROBE.replace("@Q8@", q8).replace("@LANES@", lanes)
                      .replace("@EXCHANGE@", exchange).replace("@SCHEDULER@", scheduler)
                      .replace("@PRODUCTION@", production_source())
                      .replace("@DISPATCH@", dispatch_source()))
        cls.cxx = [os.environ.get("CXX", "c++"), "-std=c++17", "-Werror",
                   "-ffp-contract=off", "-fno-strict-aliasing", "-x", "c++", "-"]
        result = subprocess.run([*cls.cxx, "-O2", "-o", str(cls.probe)], input=cls.source,
                                capture_output=True, text=True, timeout=20)
        if result.returncode:
            raise AssertionError(result.stderr)

    def run_probe(self, *args, env=None):
        return subprocess.run([self.probe, *args], env=env, capture_output=True, text=True, timeout=10)

    def test_exact_state_snapshots_output_and_optional_q8(self):
        result = self.run_probe("values")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_qk_halves_are_loaded_in_consumer_order(self):
        result = self.run_probe("reads")
        self.assertEqual(result.returncode, 0, result.stderr)

    def check_recurrence(self, schedule):
        for rows in (1, 2):
            for sigmoid in (0, 1):
                for mask in range(4):
                    with self.subTest(rows=rows, sigmoid=sigmoid, mask=mask):
                        result = self.run_probe(f"{schedule}{rows}", str(sigmoid), str(mask))
                        self.assertEqual(result.returncode, 0, result.stderr)

    def test_fixed_rows_match_oracle_and_roll_back(self):
        self.check_recurrence("fixed")

    @staticmethod
    def dispatch_env(fixed):
        env = os.environ.copy()
        if fixed is None:
            env.pop(FIXED_ENV, None)
        else:
            env[FIXED_ENV] = fixed
        return env

    def test_state_only_dispatch_preserves_q8_and_generic_routes(self):
        # Strict contract: unset/"1" -> fixed templates, "0" -> generic.
        for fixed in (None, "0", "1"):
            with self.subTest(fixed=fixed):
                result = self.run_probe("dispatch", str(int(fixed in (None, "1"))),
                                        env=self.dispatch_env(fixed))
                self.assertEqual(result.returncode, 0, result.stderr)
        # Junk values are a named refusal (abort), never silent dispatch.
        for fixed in ("", "10", "2", "true"):
            with self.subTest(fixed=fixed):
                result = self.run_probe("dispatch", "0", env=self.dispatch_env(fixed))
                self.assertEqual(result.returncode, -6, result.stderr)
                self.assertIn("invalid HERD_MUSA_GDN_FP16_FIXED", result.stderr)

    def test_faults_change_observable_results(self):
        for fault, diagnostic in (("state", "FP16 state bytes"), ("half", "FP16 state bytes"),
                                  ("snap_mask", "snapshot bytes"), ("gate_row", "FP32 output bits"),
                                  ("rounded", "FP32 output bits")):
            with self.subTest(fault=fault):
                result = self.run_probe(fault)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(diagnostic, result.stderr)
        loose = self.run_probe("dispatch-loose", "0", env=self.dispatch_env("10"))
        self.assertEqual(loose.returncode, 1, loose.stderr)
        self.assertIn("wrong GDN specialization", loose.stderr)

    def test_source_matched_elf_budget(self):
        path = os.environ.get("HERD_WAVE_N12A_ELF_JSON")
        if not path:
            self.skipTest("no source-matched mp_21 GDN ELF audit supplied")
        data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        rel = GDN.relative_to(N6.ROOT).as_posix()
        self.assertEqual(data.get("source_sha256", {}).get(rel), hashlib.sha256(GDN.read_bytes()).hexdigest(),
                         "ELF audit is not bound to the current GDN source")
        seqs = "leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel"
        seen = set()
        for row in data["gdn_leap"]["kernels"]:
            match = re.search(rf"\b(?:{KERNEL}|{seqs})<[^>]+>", row["name"])
            if match is None:
                continue
            name = re.sub(r"\s", "", match[0])
            with self.subTest(kernel=name):
                self.assertNotIn(name, seen, "duplicate GDN ELF resource record")
                seen.add(name)
                def value(*keys):
                    nums = [row[key] for key in keys if key in row]
                    self.assertTrue(nums and all(type(n) is int and n == nums[0] for n in nums),
                                    f"missing or conflicting ELF field: {keys}")
                    return nums[0]
                self.assertTrue(0 < value("smem", "shared_memory_size") <= 3072)
                self.assertEqual(value("priv", "private_memory_size"), 0)
                self.assertEqual(value("atom", "global_atomic_count"), 0)
                vgpr = value("vgpr", "temp_reg_count")
                self.assertGreater(vgpr, 0)
                print(f"N12-A {name}: {vgpr} VGPR")
        required = {f"{KERNEL}<false,{i},{q},0>" for i in ("true", "false") for q in ("true", "false")}
        required.update(f"{KERNEL}<false,true,false,{rows}>" for rows in (1, 2))
        required.update(f"{seqs}<{q},{i}>" for i in ("true", "false") for q in ("true", "false"))
        self.assertLessEqual(required, seen, "ELF audit omitted GDN specializations")


if __name__ == "__main__":
    unittest.main()
