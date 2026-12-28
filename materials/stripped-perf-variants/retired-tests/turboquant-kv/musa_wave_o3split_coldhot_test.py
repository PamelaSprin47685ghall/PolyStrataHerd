#!/usr/bin/env python3
"""Adversarial QA for QSA cold/hot physical split fix and dead-code cleanup (Wave CDM-9A).

Ordered requirements (precedence preserved; CCT subsets drive table rows below):
  R1 [Phase 1->2 4-warp x 32-lane state handoff & 0-ULP bit-exactness]:
     In `ov_saw_regq_hottail_scan`, Phase==1 publishes (top[j], sum[j]) for
     head `wave * 2 + j` (j in {0,1}) and all 128 float2 lanes of acc[0..7]
     into `rec`. Phase==2 MUST reload `top[j]`/`sum[j]` for EVERY lane in ALL
     4 warps via `ov_saw_record(rec, kh, wave * 2 + j, stride, split)` (NO
     `tid < 4` / `top[tid >> 1]` dynamic indexing that corrupts heads & spills
     priv=8 LMEM, and NO `lane == 0`-only shortcut), plus all 128 float2 lanes
     of `acc[0..7]`, achieving 0-ULP bit-exactness vs continuous Phase==0 across
     multi-head asymmetric scores, kh in {0,1}, dirty pre-filled `rec`, and
     split boundaries.
  R2 [Empty-split (`begin >= end`) x Phase x FuseMode safety]:
     When `splits > tiles` produces an empty split (`begin >= end`) and `rec`
     holds dirty poison values:
       - Phase==1 (`ov_saw_skinny_window_hot_cold`, passes `done_cnt = nullptr`)
         MUST exit without touching `done_cnt` (otherwise `kFusedMulti`
         dereferences `done_cnt == nullptr` -> GPU MMU fault).
       - Phase==2 (`ov_saw_skinny_window_hot_hot`) MUST still write empty
         headers (`hdr[0] = -INFINITY, hdr[1] = 0.0f`) for all 8 heads before
         returning (`kSplit`) or arriving on `done_cnt` (`kFusedMulti`), never
         leaving stale `rec` headers to poison downstream merge.
  R3 [Switch default OFF & fail-closed parser strictness]:
     `ov_musa_qsa_split_coldhot_enabled()` MUST return `false` when unset or
     `"0"`, `true` ONLY for `"1"`, and abort with a named diagnostic on `""`
     and any other value (`"2"`, `"01"`, `"10"`, `"true"`).
  R4 [Launch gating, `done_cnt` ownership & untouched neighbour paths]:
     `ov_launch_saw4_hot_tail_musa` gates cold/hot split kernels on `split_ch`,
     cold kernel never touches `done_cnt` or `atomicAdd`, and untouched paths
     (`ov_saw_skinny_window`, `ov_saw_skinny_seqs`, `ov_saw_skinny_merge_window`)
     keep their contracts.
  R5 [Falsified `HERD_MUSA_QSA_256T` dead-code removal]:
     `attention_overhaul.hip` MUST completely remove `HERD_MUSA_QSA_256T`,
     `ov_musa_qsa_256t_enabled`, `ov_saw_regq_scan_256t`,
     `ov_saw_regq_hottail_scan_256t`, `ov_saw_skinny_hot_256t`,
     `ov_saw_skinny_window_hot_256t`, and `ov_saw_skinny_seqs_256t`.

Standalone run:
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v \
      features/turboquant-kv/tests/musa_wave_o3split_coldhot_test.py
"""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC = ROOT / "features/turboquant-kv/src/attention_overhaul.hip"

DEAD_256T_SYMBOLS = (
    "HERD_MUSA_QSA_256T",
    "ov_musa_qsa_256t_enabled",
    "ov_saw_regq_scan_256t",
    "ov_saw_regq_hottail_scan_256t",
    "ov_saw_skinny_hot_256t",
    "ov_saw_skinny_window_hot_256t",
    "ov_saw_skinny_seqs_256t",
)


def strip_cpp_comments(text: str) -> str:
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)


def extract_braced_block(src: str, pattern: str, *, occurrence: int = 0, skip_decls: bool = True) -> str | None:
    def_spans: list[tuple[int, int]] = []
    for m in re.finditer(pattern, src):
        scan_pos = m.end()
        if skip_decls:
            if src[m.end() - 1:m.end()] == "(":
                pdepth = 1
                i = m.end()
                while i < len(src) and pdepth > 0:
                    if src[i] == "(":
                        pdepth += 1
                    elif src[i] == ")":
                        pdepth -= 1
                    i += 1
                scan_pos = i
            next_semi = src.find(";", scan_pos)
            next_brace = src.find("{", scan_pos)
            if next_brace < 0 or (next_semi >= 0 and next_semi < next_brace):
                continue
            brace = next_brace
        else:
            brace = src.find("{", m.end() - 1)
            if brace < 0:
                continue
        depth = 0
        in_str = False
        in_chr = False
        esc = False
        end_idx = -1
        for j in range(brace, len(src)):
            ch = src[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if in_chr:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == "'":
                    in_chr = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "'":
                in_chr = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_idx = j + 1
                    break
        if end_idx > 0:
            def_spans.append((m.start(), end_idx))
    if occurrence < 0:
        occurrence = len(def_spans) + occurrence
    if occurrence < 0 or occurrence >= len(def_spans):
        return None
    s, e = def_spans[occurrence]
    return src[s:e]


def extract_inner_body(block: str) -> str:
    first = block.index("{")
    last = block.rindex("}")
    return block[first + 1:last]


# ---------------------------------------------------------------------------
# C++ 128-lane 4-warp CTA witness compiled directly against extracted live
# `ov_saw_record`, `ov_saw_split_range`, Phase==1 publish, and Phase==2 reload.
# ---------------------------------------------------------------------------
CTA_WITNESS_TEMPLATE = r'''
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#define __device__
#define __forceinline__ inline
#define __syncthreads() do {} while (0)

struct float2 { float x, y; };
static inline float2 make_float2(float x, float y) { return float2{x, y}; }
static inline uint32_t fbits(float v) { uint32_t u = 0; std::memcpy(&u, &v, 4); return u; }

constexpr int kRecord = 258;
constexpr int kTile = 16;
constexpr int kHotTile = 4;

@OV_SAW_RECORD@
@OV_SAW_SPLIT_RANGE@

struct LaneState {
    float acc[8][2];
    float top[2];
    float sum[2];
    void reset() {
        for (int h = 0; h < 8; ++h) { acc[h][0] = 0.0f; acc[h][1] = 0.0f; }
        top[0] = -INFINITY; top[1] = -INFINITY;
        sum[0] = 0.0f; sum[1] = 0.0f;
    }
};

enum class ReloadMode { Live, BuggyTid4, BuggyWave0Only, BuggyHeadSwap, BuggyLane0Only, BuggyNoAcc };

// Exact 128-lane (4-warp x 32-lane) mirror of ov_saw_regq_hottail_scan's
// online-softmax tile update and 8-head V accumulation.
static void run_tile_128(
    std::array<LaneState, 128>& lanes,
    const std::vector<std::array<float, 8>>& dots_all,
    const std::vector<std::array<float, 256>>& vals_all,
    int base, int count) {
    float weights[16][8]{};
    for (int i = 0; i < count; ++i) {
        for (int hh = 0; hh < 8; ++hh) weights[i][hh] = dots_all[size_t(base + i)][size_t(hh)];
    }

    float shrink[8]{};
    // 4 warps x 2 heads/warp; every lane in wave w computes peak/factor/z/sum
    // from its OWN private top[j]/sum[j] register, mirroring GPU warp execution.
    for (int wave = 0; wave < 4; ++wave) {
        for (int j = 0; j < 2; ++j) {
            const int hh = 2 * wave + j;
            float lane_peak[32];
            float lane_dot[32];
            for (int lane = 0; lane < 32; ++lane) {
                const int tid = wave * 32 + lane;
                lane_dot[lane] = (lane < count) ? weights[lane][hh] : -INFINITY;
                lane_peak[lane] = fmaxf(lanes[size_t(tid)].top[j], lane_dot[lane]);
            }
            // Butterfly shfl_xor max reduction (offsets 16, 8, 4, 2, 1)
            for (int off = 16; off > 0; off >>= 1) {
                float nxt[32];
                for (int lane = 0; lane < 32; ++lane)
                    nxt[lane] = fmaxf(lane_peak[lane], lane_peak[lane ^ off]);
                for (int lane = 0; lane < 32; ++lane) lane_peak[lane] = nxt[lane];
            }
            float lane_z[32];
            float lane_fac[32];
            for (int lane = 0; lane < 32; ++lane) {
                const int tid = wave * 32 + lane;
                const float peak = lane_peak[lane];
                lane_fac[lane] = (peak == -INFINITY) ? 1.0f : expf(lanes[size_t(tid)].top[j] - peak);
                const float z = (peak == -INFINITY) ? 0.0f : expf(lane_dot[lane] - peak);
                lane_z[lane] = z;
                if (lane < count) weights[lane][hh] = z;
            }
            // Butterfly shfl_xor sum reduction (offsets 16, 8, 4, 2, 1)
            for (int off = 16; off > 0; off >>= 1) {
                float nxt[32];
                for (int lane = 0; lane < 32; ++lane)
                    nxt[lane] = lane_z[lane] + lane_z[lane ^ off];
                for (int lane = 0; lane < 32; ++lane) lane_z[lane] = nxt[lane];
            }
            for (int lane = 0; lane < 32; ++lane) {
                const int tid = wave * 32 + lane;
                lanes[size_t(tid)].sum[j] = fmaf(lanes[size_t(tid)].sum[j], lane_fac[lane], lane_z[lane]);
                lanes[size_t(tid)].top[j] = lane_peak[lane];
            }
            shrink[hh] = lane_fac[0];
        }
    }

    for (int tid = 0; tid < 128; ++tid) {
        for (int hh = 0; hh < 8; ++hh) {
            if (shrink[hh] != 1.0f) {
                lanes[size_t(tid)].acc[hh][0] *= shrink[hh];
                lanes[size_t(tid)].acc[hh][1] *= shrink[hh];
            }
        }
        for (int i = 0; i < count; ++i) {
            const float lo = vals_all[size_t(base + i)][size_t(2 * tid)];
            const float hi = vals_all[size_t(base + i)][size_t(2 * tid + 1)];
            if (lo != 0.0f || hi != 0.0f) {
                for (int hh = 0; hh < 8; ++hh) {
                    const float w = weights[i][hh];
                    lanes[size_t(tid)].acc[hh][0] = fmaf(w, lo, lanes[size_t(tid)].acc[hh][0]);
                    lanes[size_t(tid)].acc[hh][1] = fmaf(w, hi, lanes[size_t(tid)].acc[hh][1]);
                }
            }
        }
    }
}

static void run_phase1_publish_live(
    const std::array<LaneState, 128>& lanes, float* rec, int kh, int stride, int split) {
    float2 s_ts[8];
    for (int w = 0; w < 4; ++w) {
        for (int j = 0; j < 2; ++j) {
            s_ts[w * 2 + j] = make_float2(lanes[size_t(w * 32)].top[j], lanes[size_t(w * 32)].sum[j]);
        }
    }
    (void)s_ts;
    for (int tid = 0; tid < 128; ++tid) {
        const int lane = tid & 31;
        const int wave = tid >> 5;
        const auto& top = lanes[size_t(tid)].top;
        const auto& sum = lanes[size_t(tid)].sum;
        const auto& acc = lanes[size_t(tid)].acc;
        (void)lane; (void)wave; (void)top; (void)sum; (void)acc;
        auto body = [&]() {
@PHASE1_PUBLISH_BODY@
        };
        body();
    }
}

static void run_phase2_reload(
    ReloadMode mode, std::array<LaneState, 128>& lanes, float* rec, int kh, int stride, int split) {
    float2 s_ts[8];
    for (int h = 0; h < 8; ++h) s_ts[h] = make_float2(-INFINITY, 0.0f);
    for (int tid = 0; tid < 128; ++tid) {
        const int lane = tid & 31;
        const int wave = tid >> 5;
        auto& top = lanes[size_t(tid)].top;
        auto& sum = lanes[size_t(tid)].sum;
        auto& acc = lanes[size_t(tid)].acc;
        (void)lane; (void)wave;
        if (mode == ReloadMode::Live) {
@PHASE2_RELOAD_BODY@
        } else if (mode == ReloadMode::BuggyTid4) {
            if (tid < 8) {
                const float* hdr = ov_saw_record(rec, kh, tid, stride, split);
                if (tid < 4) { top[tid >> 1] = hdr[0]; sum[tid >> 1] = hdr[1]; }
            }
            for (int hh = 0; hh < 8; ++hh) {
                const float2 v = reinterpret_cast<const float2*>(ov_saw_record(rec, kh, hh, stride, split) + 2)[tid];
                acc[hh][0] = v.x; acc[hh][1] = v.y;
            }
        } else if (mode == ReloadMode::BuggyWave0Only) {
            if (wave == 0) {
                for (int j = 0; j < 2; ++j) {
                    const float* hdr = ov_saw_record(rec, kh, wave * 2 + j, stride, split);
                    top[j] = hdr[0]; sum[j] = hdr[1];
                }
            }
            for (int hh = 0; hh < 8; ++hh) {
                const float2 v = reinterpret_cast<const float2*>(ov_saw_record(rec, kh, hh, stride, split) + 2)[tid];
                acc[hh][0] = v.x; acc[hh][1] = v.y;
            }
        } else if (mode == ReloadMode::BuggyHeadSwap) {
            for (int j = 0; j < 2; ++j) {
                const float* hdr = ov_saw_record(rec, kh, j * 4 + wave, stride, split);
                top[j] = hdr[0]; sum[j] = hdr[1];
            }
            for (int hh = 0; hh < 8; ++hh) {
                const float2 v = reinterpret_cast<const float2*>(ov_saw_record(rec, kh, hh, stride, split) + 2)[tid];
                acc[hh][0] = v.x; acc[hh][1] = v.y;
            }
        } else if (mode == ReloadMode::BuggyLane0Only) {
            if (lane == 0) {
                for (int j = 0; j < 2; ++j) {
                    const float* hdr = ov_saw_record(rec, kh, wave * 2 + j, stride, split);
                    top[j] = hdr[0]; sum[j] = hdr[1];
                }
            }
            for (int hh = 0; hh < 8; ++hh) {
                const float2 v = reinterpret_cast<const float2*>(ov_saw_record(rec, kh, hh, stride, split) + 2)[tid];
                acc[hh][0] = v.x; acc[hh][1] = v.y;
            }
        } else if (mode == ReloadMode::BuggyNoAcc) {
            for (int j = 0; j < 2; ++j) {
                const float* hdr = ov_saw_record(rec, kh, wave * 2 + j, stride, split);
                top[j] = hdr[0]; sum[j] = hdr[1];
            }
        }
    }
    if (mode == ReloadMode::Live && @PHASE2_USES_STS@) {
        for (int tid = 0; tid < 128; ++tid) {
            const int wave = tid >> 5;
            for (int j = 0; j < 2; ++j) {
                lanes[size_t(tid)].top[j] = s_ts[wave * 2 + j].x;
                lanes[size_t(tid)].sum[j] = s_ts[wave * 2 + j].y;
            }
        }
    }
}

static void publish_final_tail(
    const std::array<LaneState, 128>& lanes, float* rec, int kh, int stride, int split) {
    for (int tid = 0; tid < 128; ++tid) {
        const int lane = tid & 31;
        const int wave = tid >> 5;
        if (lane == 0) {
            for (int j = 0; j < 2; ++j) {
                float* hdr = ov_saw_record(rec, kh, wave * 2 + j, stride, split);
                hdr[0] = lanes[size_t(tid)].top[j];
                hdr[1] = lanes[size_t(tid)].sum[j];
            }
        }
        for (int hh = 0; hh < 8; ++hh) {
            float* dst = ov_saw_record(rec, kh, hh, stride, split) + 2;
            reinterpret_cast<float2*>(dst)[tid] =
                make_float2(lanes[size_t(tid)].acc[hh][0], lanes[size_t(tid)].acc[hh][1]);
        }
    }
}

static void fill_dirty_rec(std::vector<float>& rec) {
    for (size_t i = 0; i < rec.size(); ++i) rec[i] = 777.25f + float(i % 13);
}

static void run_continuous(
    int n, int splits, int split, int kh, int stride,
    const std::vector<std::array<float, 8>>& dots_all,
    const std::vector<std::array<float, 256>>& vals_all,
    std::vector<float>& rec) {
    int begin = 0, end = 0;
    ov_saw_split_range<kTile>(n, split, splits, begin, end);
    if (begin >= end) {
        for (int hh = 0; hh < 8; ++hh) {
            float* hdr = ov_saw_record(rec.data(), kh, hh, stride, split);
            hdr[0] = -INFINITY; hdr[1] = 0.0f;
        }
        return;
    }
    std::array<LaneState, 128> lanes;
    for (auto& l : lanes) l.reset();
    const int cold_end = n & ~63;
    const int cold_hi = std::min(end, cold_end);
    const int hot_lo = std::max(begin, cold_end);
    for (int base = begin; base < cold_hi; base += kTile)
        run_tile_128(lanes, dots_all, vals_all, base, std::min(kTile, cold_hi - base));
    for (int base = hot_lo; base < end; base += kHotTile)
        run_tile_128(lanes, dots_all, vals_all, base, std::min(kHotTile, end - base));
    publish_final_tail(lanes, rec.data(), kh, stride, split);
}

static bool run_split(
    ReloadMode mode, int n, int splits, int split, int kh, int stride,
    const std::vector<std::array<float, 8>>& dots_all,
    const std::vector<std::array<float, 256>>& vals_all,
    std::vector<float>& rec,
    bool* warp_uniform_ok = nullptr) {
    if (warp_uniform_ok) *warp_uniform_ok = true;
    int begin = 0, end = 0;
    ov_saw_split_range<kTile>(n, split, splits, begin, end);
    const int cold_end = n & ~63;
    const int cold_hi = std::min(end, cold_end);
    const int hot_lo = std::max(begin, cold_end);

    // Phase 1 (ColdOnly)
    if (begin < end) {
        std::array<LaneState, 128> lanes1;
        for (auto& l : lanes1) l.reset();
        for (int base = begin; base < cold_hi; base += kTile)
            run_tile_128(lanes1, dots_all, vals_all, base, std::min(kTile, cold_hi - base));
        run_phase1_publish_live(lanes1, rec.data(), kh, stride, split);
    }

    // Phase 2 (HotOnly) — fresh CTA registers!
    if (begin >= end) {
        for (int hh = 0; hh < 8; ++hh) {
            float* hdr = ov_saw_record(rec.data(), kh, hh, stride, split);
            hdr[0] = -INFINITY; hdr[1] = 0.0f;
        }
        return true;
    }
    std::array<LaneState, 128> lanes2;
    for (auto& l : lanes2) l.reset();
    run_phase2_reload(mode, lanes2, rec.data(), kh, stride, split);
    for (int wave = 0; wave < 4; ++wave) {
        const auto& l0 = lanes2[size_t(wave * 32)];
        for (int lane = 1; lane < 32; ++lane) {
            const auto& li = lanes2[size_t(wave * 32 + lane)];
            for (int j = 0; j < 2; ++j) {
                if (fbits(li.top[j]) != fbits(l0.top[j]) || fbits(li.sum[j]) != fbits(l0.sum[j])) {
                    if (warp_uniform_ok) *warp_uniform_ok = false;
                }
            }
        }
    }
    for (int base = hot_lo; base < end; base += kHotTile)
        run_tile_128(lanes2, dots_all, vals_all, base, std::min(kHotTile, end - base));
    publish_final_tail(lanes2, rec.data(), kh, stride, split);
    return warp_uniform_ok ? *warp_uniform_ok : true;
}

struct Case {
    const char* name;
    int n;
    int splits;
    int kh;
    int kind; // 0=asymmetric_mixed, 1=cold_beats_hot, 2=hot_beats_cold, 3=all_neginf, 4=single_finite
};

static void gen_inputs(int n, int kind,
                       std::vector<std::array<float, 8>>& dots,
                       std::vector<std::array<float, 256>>& vals) {
    dots.assign(size_t(n), {});
    vals.assign(size_t(n), {});
    uint32_t st = 0x9e3779b9u ^ uint32_t(n * 131 + kind * 17);
    auto next_f = [&]() -> float {
        st ^= st << 13; st ^= st >> 17; st ^= st << 5;
        return float(int(st & 0xffffu) - 32768) * (1.0f / 16384.0f);
    };
    const int cold_end = n & ~63;
    for (int i = 0; i < n; ++i) {
        for (int hh = 0; hh < 8; ++hh) {
            if (kind == 3) {
                dots[size_t(i)][size_t(hh)] = -INFINITY;
            } else if (kind == 4) {
                dots[size_t(i)][size_t(hh)] = (i == (hh * 17) % std::max(1, n)) ? (2.5f + 0.3f * hh) : -INFINITY;
            } else if (kind == 1) {
                // Cold segment strongly dominates hot segment; exposes lane1..31 missing top[j]
                const float bias = (i < cold_end) ? (4.0f + 0.7f * hh) : (-2.0f - 0.25f * hh);
                dots[size_t(i)][size_t(hh)] = bias + 0.25f * next_f();
            } else if (kind == 2) {
                // Hot segment strongly dominates cold segment; exposes acc scaling & sum[j]
                const float bias = (i < cold_end) ? (-1.5f + 0.35f * hh) : (3.5f + 0.5f * hh);
                dots[size_t(i)][size_t(hh)] = bias + 0.25f * next_f();
            } else {
                // Distinct per-head offsets so head swaps / tid<4 aliasing cannot cancel
                dots[size_t(i)][size_t(hh)] = (float(hh) - 3.5f) * 0.85f + next_f();
            }
        }
        for (int d = 0; d < 256; ++d) {
            vals[size_t(i)][size_t(d)] = next_f();
        }
    }
}

static bool records_equal(const std::vector<float>& a, const std::vector<float>& b,
                          int kh, int stride, int split, int n, int splits, std::string& diag) {
    int begin = 0, end = 0;
    ov_saw_split_range<kTile>(n, split, splits, begin, end);
    const bool empty = (begin >= end);
    for (int hh = 0; hh < 8; ++hh) {
        const float* ra = a.data() + size_t(kh * 8 + hh) * size_t(stride) + size_t(split) * size_t(kRecord);
        const float* rb = b.data() + size_t(kh * 8 + hh) * size_t(stride) + size_t(split) * size_t(kRecord);
        const int lim = empty ? 2 : kRecord;
        for (int k = 0; k < lim; ++k) {
            if (fbits(ra[k]) != fbits(rb[k])) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "kh=%d split=%d/%d hh=%d slot=%d ref=%.9g(0x%08x) got=%.9g(0x%08x)",
                              kh, split, splits, hh, k, ra[k], fbits(ra[k]), rb[k], fbits(rb[k]));
                diag = buf;
                return false;
            }
        }
    }
    return true;
}

int main() {
    const Case cases[] = {
        {"n64_s2_cold_dom",   64,  2, 0, 1},
        {"n65_s2_straddle",   65,  2, 1, 0},
        {"n65_s2_cold_dom",   65,  2, 0, 1},
        {"n65_s2_hot_dom",    65,  2, 1, 2},
        {"n128_s4_asym",     128,  4, 0, 0},
        {"n130_s2_straddle", 130,  2, 1, 1},
        {"n130_s4_straddle", 130,  4, 1, 2},
        {"n200_s2_straddle", 200,  2, 0, 0},
        {"n200_s4_straddle", 200,  4, 1, 1},
        {"n130_s4_neginf",   130,  4, 0, 3},
        {"n130_s4_single",   130,  4, 1, 4},
        {"n63_s2_empty_cold", 63,  2, 0, 0},
        {"n1_s2_empty_split",  1,  2, 1, 0},
        {"n0_s2_empty",        0,  2, 0, 0},
    };

    const int kv_heads = 2;
    int live_checked = 0;
    for (const auto& c : cases) {
        std::vector<std::array<float, 8>> dots;
        std::vector<std::array<float, 256>> vals;
        gen_inputs(c.n, c.kind, dots, vals);
        const int stride = c.splits * kRecord;
        std::vector<float> rec_ref(size_t(kv_heads * 8) * size_t(stride));
        std::vector<float> rec_live(rec_ref.size());
        fill_dirty_rec(rec_ref);
        fill_dirty_rec(rec_live);
        for (int s = 0; s < c.splits; ++s) {
            run_continuous(c.n, c.splits, s, c.kh, stride, dots, vals, rec_ref);
            bool uniform = true;
            run_split(ReloadMode::Live, c.n, c.splits, s, c.kh, stride, dots, vals, rec_live, &uniform);
            if (!uniform) {
                std::fprintf(stderr, "LIVE WARP-UNIFORM VIOLATION on %s split=%d/%d\n", c.name, s, c.splits);
                return 2;
            }
            std::string diag;
            if (!records_equal(rec_ref, rec_live, c.kh, stride, s, c.n, c.splits, diag)) {
                std::fprintf(stderr, "LIVE MISMATCH on %s: %s\n", c.name, diag.c_str());
                return 2;
            }
            ++live_checked;
        }
    }

    // Counterexample falsification: prove every lazy/buggy Phase==2 implementation
    // fails loudly on a straddling split (n=130, splits=2, split=1 covers [80, 130)
    // crossing cold_end=128 with cold [80,128) and hot [128,130)).
    struct Mutant { const char* name; ReloadMode mode; int kind; bool must_fail_rec; };
    const Mutant mutants[] = {
        {"buggy_tid4_old_bug",    ReloadMode::BuggyTid4,      0, true},
        {"buggy_wave0_only",      ReloadMode::BuggyWave0Only, 0, true},
        {"buggy_head_swap",       ReloadMode::BuggyHeadSwap,  0, true},
        {"buggy_lane0_only_top",  ReloadMode::BuggyLane0Only, 1, false},
        {"buggy_missing_acc",     ReloadMode::BuggyNoAcc,     1, true},
    };
    for (const auto& m : mutants) {
        std::vector<std::array<float, 8>> dots;
        std::vector<std::array<float, 256>> vals;
        gen_inputs(130, m.kind, dots, vals);
        const int splits = 2, split = 1, kh = 1, stride = splits * kRecord;
        std::vector<float> rec_ref(size_t(kv_heads * 8) * size_t(stride));
        std::vector<float> rec_mut(rec_ref.size());
        fill_dirty_rec(rec_ref);
        fill_dirty_rec(rec_mut);
        run_continuous(130, splits, split, kh, stride, dots, vals, rec_ref);
        bool uniform = true;
        run_split(m.mode, 130, splits, split, kh, stride, dots, vals, rec_mut, &uniform);
        std::string diag;
        const bool rec_eq = records_equal(rec_ref, rec_mut, kh, stride, split, 130, splits, diag);
        if (m.must_fail_rec ? rec_eq : (rec_eq && uniform)) {
            std::fprintf(stderr, "MUTANT NOT CAUGHT: %s (rec_eq=%d uniform=%d)\n", m.name, int(rec_eq), int(uniform));
            return 3;
        }
    }

    std::printf("CTA_WITNESS_OK checked=%d mutants=%zu\n", live_checked, sizeof(mutants) / sizeof(mutants[0]));
    return 0;
}
'''


SWITCH_PROBE_TEMPLATE = r'''
#include <cstdio>
#include <cstdlib>
#include <cstring>

@SWITCH_FN@

int main() {
    const bool enabled = ov_musa_qsa_split_coldhot_enabled();
    std::printf("%d\n", enabled ? 1 : 0);
    return 0;
}
'''


class WaveCdm9aQsaSplitAdversarialTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_src = SRC.read_text(encoding="utf-8")
        cls.src = strip_cpp_comments(cls.raw_src)
        cls.scan_fn = extract_braced_block(cls.src, r"ov_saw_regq_hottail_scan\s*\(")
        cls.switch_fn = extract_braced_block(
            cls.src, r"static\s+inline\s+bool\s+ov_musa_qsa_split_coldhot_enabled\s*\("
        )
        cls.record_fn = extract_braced_block(
            cls.src, r"__device__\s+__forceinline__\s+float\*\s+ov_saw_record\s*\("
        )
        cls.range_fn = extract_braced_block(
            cls.src, r"template\s*<\s*int\s+Tile\s*>\s*__device__\s*__forceinline__\s*void\s+ov_saw_split_range\s*\("
        )

    # ------------------------------------------------------------------
    # R1: Phase==1 publish + Phase==2 4-warp x 32-lane reload + 0-ULP CTA witness
    # ------------------------------------------------------------------
    def test_r1_phase2_static_reload_and_zero_dynamic_index(self) -> None:
        self.assertIsNotNone(self.scan_fn, "ov_saw_regq_hottail_scan missing")
        p2 = extract_braced_block(self.scan_fn, r"if\s+constexpr\s*\(\s*Phase\s*==\s*2\s*\)")
        self.assertIsNotNone(p2, "Phase == 2 reload block missing in ov_saw_regq_hottail_scan")
        # Forbid the exact dynamic-index bug that caused cross-warp corruption and priv=8 LMEM spill.
        self.assertNotRegex(p2, r"\b(?:top|sum)\s*\x5b\s*tid\b", "Phase==2 still dynamically indexes top/sum by tid!")
        self.assertNotRegex(p2, r"if\s*\(\s*tid\s*<\s*[48]\s*\)", "Phase==2 still gates top/sum reload on tid < 4/8!")
        self.assertRegex(
            p2,
            r"ov_saw_record\s*\(\s*rec\s*,\s*kh\s*,\s*wave\s*\*\s*2\s*\+\s*j\s*,\s*stride\s*,\s*split\s*\)",
            "Phase==2 must index header by `wave * 2 + j`",
        )
        uses_sts = "s_ts[" in p2
        if uses_sts:
            self.assertRegex(p2, r"s_ts\s*\x5b\s*wave\s*\*\s*2\s*\+\s*j\s*\x5d\.x\s*=\s*hdr\s*\x5b\s*0\s*\x5d")
            self.assertRegex(p2, r"s_ts\s*\x5b\s*wave\s*\*\s*2\s*\+\s*j\s*\x5d\.y\s*=\s*hdr\s*\x5b\s*1\s*\x5d")
            self.assertIn("__syncthreads();", p2, "Phase==2 shared s_ts reload must end with __syncthreads()")
        else:
            self.assertNotRegex(p2, r"if\s*\(\s*lane\s*==\s*0\s*\)", "Phase==2 must reload top/sum for all 32 lanes, not lane==0!")
            self.assertRegex(p2, r"top\s*\x5b\s*j\s*\x5d\s*=\s*hdr\s*\x5b\s*0\s*\x5d")
            self.assertRegex(p2, r"sum\s*\x5b\s*j\s*\x5d\s*=\s*hdr\s*\x5b\s*1\s*\x5d")
        self.assertRegex(p2, r"acc\s*\x5b\s*hh\s*\x5d\s*\x5b\s*0\s*\x5d\s*=\s*v\.x")
        self.assertRegex(p2, r"acc\s*\x5b\s*hh\s*\x5d\s*\x5b\s*1\s*\x5d\s*=\s*v\.y")

    def test_r1_cta128_live_phase_roundtrip_and_mutants(self) -> None:
        self.assertIsNotNone(self.scan_fn)
        self.assertIsNotNone(self.record_fn)
        self.assertIsNotNone(self.range_fn)
        p1 = extract_braced_block(self.scan_fn, r"if\s+constexpr\s*\(\s*Phase\s*==\s*1\s*\)")
        p2 = extract_braced_block(self.scan_fn, r"if\s+constexpr\s*\(\s*Phase\s*==\s*2\s*\)")
        self.assertIsNotNone(p1, "Phase == 1 publish block missing")
        self.assertIsNotNone(p2, "Phase == 2 reload block missing")
        self.assertNotIn("smem_u", p2, "Phase==2 should load directly from rec without shared staging races")
        self.assertNotIn("shrink", p2)

        cpp = (
            CTA_WITNESS_TEMPLATE
            .replace("@OV_SAW_RECORD@", self.record_fn)
            .replace("@OV_SAW_SPLIT_RANGE@", self.range_fn)
            .replace("@PHASE1_PUBLISH_BODY@", extract_inner_body(p1))
            .replace("@PHASE2_RELOAD_BODY@", extract_inner_body(p2))
            .replace("@PHASE2_USES_STS@", "true" if "s_ts[" in p2 else "false")
        )
        with tempfile.TemporaryDirectory() as work:
            exe = pathlib.Path(work) / "cta128_witness"
            build = subprocess.run(
                ["c++", "-std=c++17", "-O2", "-ffp-contract=off", "-fno-strict-aliasing", "-x", "c++", "-", "-o", str(exe)],
                input=cpp,
                text=True,
                capture_output=True,
                timeout=30,
            )
            self.assertEqual(build.returncode, 0, f"CTA witness compile failed:\n{build.stderr}")
            run = subprocess.run([str(exe)], text=True, capture_output=True, timeout=15)
            self.assertEqual(run.returncode, 0, f"CTA witness failed:\n{run.stderr}\n{run.stdout}")
            self.assertIn("CTA_WITNESS_OK", run.stdout)

    # ------------------------------------------------------------------
    # R2: Empty-split (`begin >= end`) x Phase x FuseMode adversarial contract
    # ------------------------------------------------------------------
    def test_r2_empty_split_phase1_phase2_safety(self) -> None:
        """When splits > tiles yields begin >= end (e.g. n=16, splits=2, split=1):
        - Phase==1 (hot_cold passes done_cnt=nullptr) MUST return before kFusedMulti!
        - Phase==2 (hot_hot) MUST initialize hdr[0]=-INFINITY, hdr[1]=0.0f before
          returning (kSplit) or participating in done_cnt (kFusedMulti), so dirty
          `rec` memory never poisons downstream merge.
        """
        self.assertIsNotNone(self.scan_fn)
        self.assertIsNotNone(self.record_fn)
        m_range = re.search(r"ov_saw_split_range<[^>]+>\s*\([^;]+\)\s*;", self.scan_fn)
        m_main = re.search(r"if\s*\(\s*Selected\s*\|\|\s*begin\s*<\s*end\s*\)", self.scan_fn)
        self.assertIsNotNone(m_range, "ov_saw_split_range call missing")
        self.assertIsNotNone(m_main, "Main `if (Selected || begin < end)` guard missing")
        pre_main = self.scan_fn[m_range.end():m_main.start()]

        # Bug caught here: guarding the empty-split handler with `Phase == 0` alone leaves
        # BOTH Phase==1 (falls through into kFusedMulti with done_cnt==nullptr -> MMU fault!)
        # AND Phase==2 (skips hdr=-inf/0 write -> dirty `rec` poisons merge!).
        self.assertNotRegex(
            pre_main,
            r"if\s+constexpr\s*\(\s*!\s*Selected\s*&&\s*Phase\s*==\s*0\s*\)",
            "Empty-split handler is restricted to `Phase == 0`: Phase==1 falls through into "
            "kFusedMulti with done_cnt==nullptr (null deref!) and Phase==2 skips writing "
            "`hdr[0]=-INFINITY, hdr[1]=0.0f` (dirty rec poisons merge)!",
        )

        # Compile and execute the live extracted pre_main block across the CCT matrix:
        #   Phase {0, 1, 2} x FuseMode {kSplit, kFusedMulti} x empty split (begin==end)
        empty_cpp = r'''
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define __device__
#define __forceinline__ inline

struct float2 { float x, y; };
static inline float2 make_float2(float x, float y) { return float2{x, y}; }
static inline uint32_t fbits(float v) { uint32_t u = 0; std::memcpy(&u, &v, 4); return u; }

constexpr int kRecord = 258;
enum class QsaFuseMode { kSplit = 0, kDirectSplit1 = 1, kFusedMulti = 2 };

@OV_SAW_RECORD@

template <bool Selected, QsaFuseMode FuseMode, int Phase>
static bool run_pre_main_lane(
    int tid, int kh, int split, int stride, int begin, int end,
    float* rec, float* out, uint32_t* done_cnt) {
    (void)out;
    (void)done_cnt;
    bool returned = true;
    [&]() {
@PRE_MAIN_BODY@
        returned = false;
    }();
    return returned;
}

int main() {
    const int kv_heads = 2, splits = 2, split = 1, kh = 1, stride = splits * kRecord;
    std::vector<float> out(size_t(kv_heads * 8) * 256u, 0.0f);
    uint32_t done_slot = 0u;

    auto headers_empty = [&](const std::vector<float>& rec) -> bool {
        for (int hh = 0; hh < 8; ++hh) {
            const float* h = ov_saw_record(const_cast<float*>(rec.data()), kh, hh, stride, split);
            if (fbits(h[0]) != fbits(-INFINITY) || fbits(h[1]) != fbits(0.0f)) return false;
        }
        return true;
    };

    // Case 1: Phase==1 (hot_cold) with kFusedMulti & done_cnt==nullptr MUST return early (never fall through!)
    {
        std::vector<float> rec(size_t(kv_heads * 8) * size_t(stride), 777.25f);
        for (int tid = 0; tid < 128; ++tid) {
            const bool ret = run_pre_main_lane<false, QsaFuseMode::kFusedMulti, 1>(
                tid, kh, split, stride, 16, 16, rec.data(), out.data(), nullptr);
            if (!ret) {
                std::fprintf(stderr, "R2 FAIL: Phase==1 empty split fell through toward kFusedMulti!\n");
                return 1;
            }
        }
    }
    // Case 2: Phase==2 (hot_hot) with kSplit MUST overwrite dirty rec headers with (-INF, 0) and return
    {
        std::vector<float> rec(size_t(kv_heads * 8) * size_t(stride), 777.25f);
        for (int tid = 0; tid < 128; ++tid) {
            const bool ret = run_pre_main_lane<false, QsaFuseMode::kSplit, 2>(
                tid, kh, split, stride, 16, 16, rec.data(), out.data(), nullptr);
            if (!ret) {
                std::fprintf(stderr, "R2 FAIL: Phase==2 kSplit empty split did not return!\n");
                return 2;
            }
        }
        if (!headers_empty(rec)) {
            std::fprintf(stderr, "R2 FAIL: Phase==2 kSplit left dirty rec headers!\n");
            return 3;
        }
    }
    // Case 3: Phase==2 (hot_hot) with kFusedMulti & valid done_cnt MUST overwrite dirty rec headers AND fall through to done_cnt arrival
    {
        std::vector<float> rec(size_t(kv_heads * 8) * size_t(stride), 777.25f);
        for (int tid = 0; tid < 128; ++tid) {
            const bool ret = run_pre_main_lane<false, QsaFuseMode::kFusedMulti, 2>(
                tid, kh, split, stride, 16, 16, rec.data(), out.data(), &done_slot);
            if (ret) {
                std::fprintf(stderr, "R2 FAIL: Phase==2 kFusedMulti empty split skipped done_cnt arrival!\n");
                return 4;
            }
        }
        if (!headers_empty(rec)) {
            std::fprintf(stderr, "R2 FAIL: Phase==2 kFusedMulti left dirty rec headers!\n");
            return 5;
        }
    }
    // Case 4: Phase==0 parity with Phase==2 on kSplit
    {
        std::vector<float> rec(size_t(kv_heads * 8) * size_t(stride), 777.25f);
        for (int tid = 0; tid < 128; ++tid) {
            const bool ret = run_pre_main_lane<false, QsaFuseMode::kSplit, 0>(
                tid, kh, split, stride, 16, 16, rec.data(), out.data(), nullptr);
            if (!ret) return 6;
        }
        if (!headers_empty(rec)) return 7;
    }
    std::printf("EMPTY_SPLIT_OK\n");
    return 0;
}
'''
        empty_cpp = empty_cpp.replace("@OV_SAW_RECORD@", self.record_fn).replace("@PRE_MAIN_BODY@", pre_main)
        with tempfile.TemporaryDirectory() as work:
            exe = pathlib.Path(work) / "empty_split_witness"
            build = subprocess.run(
                ["c++", "-std=c++17", "-O2", "-x", "c++", "-", "-o", str(exe)],
                input=empty_cpp,
                text=True,
                capture_output=True,
                timeout=20,
            )
            self.assertEqual(build.returncode, 0, f"Empty-split witness compile failed:\n{build.stderr}")
            run = subprocess.run([str(exe)], text=True, capture_output=True, timeout=10)
            self.assertEqual(run.returncode, 0, f"Empty-split witness failed:\n{run.stderr}\n{run.stdout}")
            self.assertIn("EMPTY_SPLIT_OK", run.stdout)

    # ------------------------------------------------------------------
    # R3: Real compiled execution of `ov_musa_qsa_split_coldhot_enabled()`
    # ------------------------------------------------------------------
    def test_r3_switch_strictness_table_driven_runtime(self) -> None:
        self.assertIsNotNone(self.switch_fn, "ov_musa_qsa_split_coldhot_enabled() missing")
        cpp = SWITCH_PROBE_TEMPLATE.replace("@SWITCH_FN@", self.switch_fn)
        with tempfile.TemporaryDirectory() as work:
            exe = pathlib.Path(work) / "switch_probe"
            build = subprocess.run(
                ["c++", "-std=c++17", "-O2", "-x", "c++", "-", "-o", str(exe)],
                input=cpp,
                text=True,
                capture_output=True,
                timeout=20,
            )
            self.assertEqual(build.returncode, 0, f"Switch probe compile failed:\n{build.stderr}")

            # Compact table: (env_value_or_None, expect_abort, expected_stdout_or_err_substr)
            cases = [
                (None,   False, "0"),
                ("0",    False, "0"),
                ("1",    False, "1"),
                ("",     True,  "HERD_MUSA_QSA_SPLIT_COLDHOT"),
                ("2",    True,  "HERD_MUSA_QSA_SPLIT_COLDHOT"),
                ("01",   True,  "HERD_MUSA_QSA_SPLIT_COLDHOT"),
                ("10",   True,  "HERD_MUSA_QSA_SPLIT_COLDHOT"),
                ("true", True,  "HERD_MUSA_QSA_SPLIT_COLDHOT"),
            ]
            base_env = {k: v for k, v in os.environ.items() if k != "HERD_MUSA_QSA_SPLIT_COLDHOT"}
            for val, expect_abort, expected in cases:
                with self.subTest(env=val):
                    env = dict(base_env)
                    if val is not None:
                        env["HERD_MUSA_QSA_SPLIT_COLDHOT"] = val
                    p = subprocess.run([str(exe)], env=env, text=True, capture_output=True, timeout=10)
                    if expect_abort:
                        self.assertNotEqual(p.returncode, 0, f"value={val!r} should abort, got stdout={p.stdout!r}")
                        self.assertIn(expected, p.stderr, f"missing named refusal for value={val!r}")
                    else:
                        self.assertEqual(p.returncode, 0, f"value={val!r} aborted unexpectedly: {p.stderr}")
                        self.assertEqual(p.stdout.strip(), expected)

    # ------------------------------------------------------------------
    # R4: Launch gating, cold-kernel zero-atomic/done_cnt & untouched neighbours
    # ------------------------------------------------------------------
    def test_r4_launch_gating_and_neighbours(self) -> None:
        cold = extract_braced_block(self.src, r"ov_saw_skinny_window_hot_cold\s*\(")
        hot = extract_braced_block(self.src, r"ov_saw_skinny_window_hot_hot\s*\(")
        self.assertIsNotNone(cold, "ov_saw_skinny_window_hot_cold missing")
        self.assertIsNotNone(hot, "ov_saw_skinny_window_hot_hot missing")
        self.assertRegex(cold, r"ov_saw_regq_hottail_scan<[^>]*,\s*1\s*>")
        self.assertRegex(hot, r"ov_saw_regq_hottail_scan<[^>]*,\s*2\s*>")
        self.assertNotIn("done_cnt", cold)
        self.assertNotIn("atomicAdd", cold)

        launch = extract_braced_block(self.src, r"static\s+void\s+ov_launch_saw4_hot_tail_musa\s*\(")
        self.assertIsNotNone(launch, "ov_launch_saw4_hot_tail_musa missing")
        self.assertRegex(launch, r"split_ch\s*=\s*ov_musa_qsa_split_coldhot_enabled\s*\(")
        self.assertIn("ov_saw_skinny_window_hot_cold", launch)
        self.assertIn("ov_saw_skinny_window_hot_hot", launch)
        self.assertIn("if (split_ch)", launch)

        sel = extract_braced_block(self.src, r"ov_saw_skinny_window\s*\(")
        seqs = extract_braced_block(self.src, r"void\s+ov_saw_skinny_seqs\s*\(")
        merge = extract_braced_block(self.src, r"ov_saw_skinny_merge_window\s*\(")
        self.assertIsNotNone(sel)
        self.assertIsNotNone(seqs)
        self.assertIsNotNone(merge)
        self.assertNotIn("Phase", sel)
        self.assertNotIn("split_coldhot", seqs)
        self.assertIn("ov_saw_skinny_merge_row", merge)

    # ------------------------------------------------------------------
    # R5: Complete removal of falsified HERD_MUSA_QSA_256T dead code
    # ------------------------------------------------------------------
    def test_r5_dead_qsa_256t_removed(self) -> None:
        for sym in DEAD_256T_SYMBOLS:
            with self.subTest(symbol=sym):
                self.assertIsNone(
                    re.search(rf"\b{re.escape(sym)}\b", self.raw_src),
                    f"Falsified dead symbol `{sym}` still present in {SRC.name}",
                )


if __name__ == "__main__":
    unittest.main()
