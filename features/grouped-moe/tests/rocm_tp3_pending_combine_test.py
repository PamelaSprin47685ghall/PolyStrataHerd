#!/usr/bin/env python3
"""Run production MoE handoff and GR dispatch on the host, without a GPU.

Set HERD_TEST_SEAMS and HERD_TEST_TP3_HIP to exercise a separate ROCm tree.
The producer can either reduce immediately or defer until the next GR read.
Only the device launches are replaced; the HIP local sum runs on real data.
"""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SRC = Path(__file__).resolve().parents[1] / 'src'


def definition(source, start):
    begin = source.index('\n' + start) + 1
    end = source.index('\n}', begin) + 2
    return source[begin:end] + (';' if start.startswith('struct ') else '')


PREAMBLE = r'''
#define STRATA_USE_HIP 1
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#define __device__
#define __forceinline__ inline
#define __expf std::exp
struct float4 { float x, y, z, w; };
float4 make_float4(float x, float y, float z, float w) { return {x,y,z,w}; }
struct Engine {};
struct Dev { const void* p = nullptr; float scale = 1; };
struct Qwen4 : Engine {
    struct GrWeights { Dev norm, down_inject, down, up, inject; };
    struct { bool dump = false; } opt_;
    float snapshots[2]{};
    struct Row { int seq; float* snap; } rows_of_[4]{{1,snapshots},{1,nullptr},{2,snapshots+1},{2,nullptr}};
    int n_rows_of_ = 4;
    int n_embd_ = 2048, hc_ = 4, hc_lr_ = 128;
    float scratch = 0, rms_eps_ = 0;
    float *gr_xn_ = &scratch, *gr_lo_ = &scratch;
    void* st_ = this;
};
'''

LAUNCHES = r'''
PendingMoeCombine g_pending_moe_combine;
MoeCombineAlreadyDone g_moe_combine_already_done;
bool g_allow_defer_moe_combine = true, g_allow_defer_tp2_moe_ar = true;
bool imma_repack_active() { return true; }
bool rocm_ar_gr_prep_enabled() { return true; }
bool take_collective = false, distinct_snapshots = false;
bool rocm_tp3_gr_u8_enabled() { return take_collective; }
size_t imma_work_scratch_bytes(size_t n) { return n; }

enum Mode { U8, Compact, AsymDeclined, AsymRejected, AsymAccepted };
Mode mode;
int cards, writes;
struct Rank { int rank; struct { bool run_shared; } geom; } owner;

namespace gm {
constexpr int kSymTp3MaxRows = 16;
Rank* sym_tp3_lookup_stream(void*) { return cards == 3 ? &owner : nullptr; }
Rank* sym_tp2_lookup_stream(void*) { return cards == 2 ? &owner : nullptr; }
bool sym_tp2_rocm_ar_gr_prep_ready(int rows) { return rows <= 16; }
struct ImmaGrMatDesc {
    int n_out_padded = 128, n_out = 128, n_in = 2048, smooth_off = 0;
    bool is_u4 = false;
    void* base = nullptr;
};
struct ImmaSegCompactX { int seg_u32, seg_scales, seg_sums; size_t used_bytes = 0; };
using herd::grouped_moe::RocmTp3GrU8;
struct ImmaGrFusedMoeCombine { const float *fo, *sg, *d, *w, *inject; int n_used; const RocmTp3GrU8* tp3 = nullptr; };
struct ImmaU4DenseMeta { int asym_group = 128, n_in, n_out; void* base; } meta;
struct ImmaGrAsymStage1Ptrs { int seg_u32, seg_sc, seg_gsum, seg_xsum; };
struct ImmaGrAsymDesc { int group_size = 128; };
struct ImmaGrAsymLayout {};
ImmaGrAsymLayout imma_gr_asym_layout(...) { return {}; }
ImmaGrAsymDesc imma_gr_asym_make_desc(...) { return {}; }
ImmaU4DenseMeta* imma_lookup_u4_dense(const void*) { return mode >= AsymDeclined ? &meta : nullptr; }
void* imma_lookup_decode_scratch(Qwen4*, size_t* n) { static char buf[65536]; *n=sizeof buf; return buf; }
size_t imma_align16(size_t n) { return (n+15)&~size_t(15); }
bool imma_carve_seg_compact_x(...) { return true; }
bool imma_gr_asym_validate_skip_prep(...) { return mode != AsymDeclined; }

// Model the first output lane. The peer contributions are exactly representable.
bool reduce(int world, int rank, bool shared, float* r, const float* fo, const float* sg,
            const float* d, const float* w, const int32_t* ids, const float* inj) {
    if (!ids || rank != owner.rank || cards != world) throw std::runtime_error("invalid collective");
    float4 a,b;
    sym_tp3_moe_combine_local_f4x2(0,0,shared,fo,sg,d,w,ids,8,a,b);
    *r += *inj * (a.x + (world == 3 ? 12 : 4));
    ++writes;
    return true;
}
bool sym_tp3_moe_combine_allreduce_gr_write(int rank, bool shared, float* r, const float* fo,
        const float* sg,const float* d,const float* w,const int32_t* ids,const float* inj, ...) {
    return reduce(3,rank,shared,r,fo,sg,d,w,ids,inj);
}
bool sym_tp2_moe_combine_allreduce_gr_write(int rank,float* r,const float* fo,const float* sg,
        const float* d,const float* w,const int32_t* ids,const float* inj, ...) {
    return reduce(2,rank,true,r,fo,sg,d,w,ids,inj);
}
template<class... Args> bool sym_tp3_moe_combine_allreduce_gr_prep(Args... a) {
    return mode == AsymAccepted && sym_tp3_moe_combine_allreduce_gr_write(a...);
}
template<class... Args> bool sym_tp2_moe_combine_ar_gr_prep(Args... a) {
    return mode == AsymAccepted && sym_tp2_moe_combine_allreduce_gr_write(a...);
}
void local(float* r,const float* fo,const float* d,const float* w,const float* inj) {
    float x = *fo * 0.5f;
    for (int i=0;i<8;i++) x = fmaf(w[i],d[i*2048],x);
    *r += *inj * x;
    ++writes;
}
bool q4_moe_combine_gr_write_musa(float* r,const float* fo,const float*,const float* d,
        const float* w,const float*,const int32_t*,const float* inj,...) {
    local(r,fo,d,w,inj); return true;
}
float observed;
bool q4_gr_norm_compact_musa(float* r,...) { observed = *r; return true; }
bool q4_moe_combine_gr_norm_compact_musa(float* r,const float* fo,const float*,const float* d,
        const float* w,const float* inj,...) {
    local(r,fo,d,w,inj); observed = *r; return true;
}
bool imma_gr_down_k4_seg_and_up_gate_mean(...) { return true; }
bool full_gr(const ImmaGrMatDesc&,const ImmaGrMatDesc&,float* r,const float*,const float*,
             const float*,float*,float*,float*,float*,int,int,int,int,float,bool,bool,
             const ImmaGrFusedMoeCombine* mc,...) {
    if (mode == Compact) return false;
    if (mc && mc->tp3) {
        const auto& p = *mc->tp3;
        if (!distinct_snapshots || !p.moe || p.ao || p.n_used != 8) throw std::runtime_error("invalid TP3 handoff");
        reduce(3,p.rank,p.run_shared,r,p.fo,p.sg,p.d,p.w,p.ids,p.inject);
    } else if (mc) local(r,mc->fo,mc->d,mc->w,mc->inject);
    observed = *r;
    return true;
}
bool imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(const ImmaGrAsymDesc&,const ImmaGrAsymDesc&,
        float* r,const float*,const float*,const float*,float*,float*,float*,float*,int,int,int,int,
        float,bool,bool,const ImmaGrFusedMoeCombine* mc,...) {
    if (mc) local(r,mc->fo,mc->d,mc->w,mc->inject);
    observed = *r;
    return true;
}
auto imma_gr_fused_norm_down_and_up_gate_mean = full_gr;
}

bool q4_gr_make_desc(const Dev&,gm::ImmaGrMatDesc*) { return true; }
bool musa_gr_r16_single_launch_enabled() { return false; }
[[noreturn]] bool unexpected(...) { throw std::runtime_error("unexpected path"); }
auto original_q4_moe_combine_gr_write = unexpected;
auto imma_quantize_q8_1 = unexpected;
auto q4_gr_should_skip_out_xq = unexpected;
namespace gm {
auto sym_tp2_allreduce_gr_prep_f32 = unexpected;
auto sym_tp3_allreduce_gr_prep = unexpected;
auto imma_gr_singlepass_norm_down_and_up_gate_mean = unexpected;
auto imma_gr_64cta_fused_norm_down_and_up_gate_mean = unexpected;
auto imma_gr_r16_single_launch_norm_down_and_up_gate_mean = unexpected;
auto imma_gr_r8_imma_norm_down_and_up_gate_mean = unexpected;
}
'''

CASES = r'''
int main() {
    Qwen4 e;
    Qwen4::GrWeights gr;
    gr.norm.p = gr.down.p = gr.up.p = &e;
    alignas(16) float r, fo[2048] = {6};
    float sg = 0, inj = 2, out;
    float w[8] = {0,0.5f};
    int32_t ids[8] = {-1,1,-1,-1,-1,-1,-1,-1};
    alignas(16) float d[8*2048]{};
    d[2048] = 10;
    int failures = 0, tests = 0;
    // Exercise deferred ownership even on trees whose TP3 producer writes immediately.
    struct Scenario { int world, rank; bool shared; float expected; bool pending = false; };
    for (Scenario sc : {Scenario{1,0,true,17}, {2,1,true,25}, {3,0,true,41},
                        {3,1,false,35}, {3,2,true,41},
                        {3,0,true,41,true}, {3,1,false,35,true}, {3,2,true,41,true}}) {
        cards = sc.world;
        owner = {sc.rank,{sc.shared}};
        for (int mode_id : {0,1,2,3}) {
        take_collective = mode_id != 0;
        distinct_snapshots = (mode_id == 0 || mode_id == 1);
        e.rows_of_[2].snap = e.snapshots + (mode_id == 2 ? 0 : 1);
        e.rows_of_[1].snap = mode_id == 3 ? e.snapshots : nullptr;
        for (Mode variant : {U8, Compact, AsymDeclined, AsymRejected, AsymAccepted}) {
            mode = variant;
            for (int n : {2,4}) {
                r = 1; writes = 0; gm::observed = -1;
                d[0] = cards == 1 ? 0 : NAN;
                if (sc.pending) {
                    g_pending_moe_combine = {&r,fo,&sg,d,w,&inj,2048,8,4,n,e.st_,
                                             true,ids,-1,sc.rank,sc.shared};
                } else {
                    q4_moe_combine_gr_write_seam(&r,fo,&sg,d,w,
                            nullptr,ids,&inj,nullptr,0,2048,8,4,n,e.st_);
                }
                bool ok = q4_gr_try_seg_fused(&e,gr,&r,nullptr,nullptr,&out,nullptr,nullptr,n,false);
                flush_pending_moe_combine();
                ++tests;
                if (!ok || writes != 1 || r != sc.expected || gm::observed != sc.expected) {
                    std::fprintf(stderr,"world=%d rank=%d pending=%d variant=%d rows=%d expected=%g got=%g GR=%g writes=%d\n",
                                 cards,sc.rank,sc.pending,mode,n,sc.expected,r,gm::observed,writes);
                    ++failures;
                }
            }
        }
        }
    }
    std::printf("pending combine: %d failures in %d cases\n", failures, tests);
    return failures != 0;
}
'''


class PendingCombine(unittest.TestCase):
    def test_residual_seen_by_gr(self):
        from seams_loader import load_grouped_moe_seams_sources
        seams = load_grouped_moe_seams_sources(os.environ.get('HERD_TEST_SEAMS', SRC / 'seams.cpp'))
        hip = Path(os.environ.get('HERD_TEST_TP3_HIP', SRC / 'musa_sym_tp3.hip')).read_text()
        source = '\n'.join([
            PREAMBLE,
            '#include <herd/env.hpp>',
            '#include "rocm_tp3_gr_u8.hpp"',
            definition(seams, 'struct PendingMoeCombine {'),
            definition(seams, 'struct MoeCombineAlreadyDone {'),
            definition(hip, '__device__ __forceinline__ void sym_tp3_moe_combine_local_f4x2('),
            LAUNCHES,
            definition(seams, 'inline void flush_pending_moe_combine() {'),
            definition(seams, 'void q4_moe_combine_gr_write_seam(float* r,'),
            definition(seams, 'bool q4_gr_try_seg_fused(Qwen4* e,'),
            CASES,
        ])
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'pending'
            subprocess.run(['c++', '-std=c++17', '-fno-strict-aliasing', '-I', SRC, '-I', SRC.parent.parent / 'core' / 'include', '-x', 'c++', '-', '-o', exe],
                           input=source, text=True, check=True)
            env = {k: v for k, v in os.environ.items() if not k.startswith('HERD_')}
            subprocess.run([exe], env=env, check=True)


if __name__ == '__main__':
    unittest.main()
