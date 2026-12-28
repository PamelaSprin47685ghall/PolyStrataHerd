#!/usr/bin/env python3
"""Exercise the production staged GDN decision with observable launch boundaries."""

import os
import resource
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import musa_wave_n12a_gdn_fp16_liveness_test as host
else:
    import musa_wave_n12a_gdn_fp16_liveness_test as host


SWITCH = 'HERD_MUSA_GDN_HEAD32_STAGED_R2'

HARNESS = r'''
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "imma_u4_experts.hpp"
#define __MUSA_BUILD__ 1

alignas(64) static float qkv[2*12288], gate[2*16384], norm[128], raw[8192],
    proj[2*12288], codes[2304], alpha[64], beta[64], state[262144], snaps[524288], ao[4096];
static int weight, stream;
struct Qwen4 {
    struct Options { bool dump=false; } opt_;
    struct Block {
        struct Weight { const void* p = &weight; int n_in=4096, n_out=2048; float scale=.375f; } wo;
        const float* o_norm = norm;
    };
    int v_heads_=32, k_heads_=16, s_dim_=128, d_inner_=4096, n_embd_=2048;
    int conv_dim_=8192, buf_rows_=2, rows_=2;
    float *qkv_=qkv, *qkv_gate_=gate, *gated_=raw, *proj_=proj, *ao_=ao, *alpha_=alpha, *beta_=beta;
    void *q8_=codes, *st_=&stream;
    float rms_eps_=1e-5f;
    std::size_t rec_n_=262144;
    unsigned snap_bits_=3;
};
namespace strata::poly { const float* fp(const float* p) { return p; } }
static Qwen4 engine;
static bool registered=true, tp2=false, reject=false, sigmoid=true;
static float* snap_ptr;
static int launches;

// Isolate only registry storage; execute both real eligibility checks before
// either launch. The older generic check alone permits 2112 and 1984 padding.
namespace gm = herd::grouped_moe;
static gm::ImmaU4DenseMeta meta{&weight, 4096, 2048};
namespace herd::grouped_moe {
const ImmaU4DenseMeta* imma_lookup_u4_dense(const void* w) noexcept {
    return registered && w==&weight ? &meta : nullptr;
}
const void* tp2_lookup_dense(const void* w) noexcept { return tp2 ? w : nullptr; }
}
@GENERIC_PROBE@
bool musa_gdn_vsplit_wo_eligible(const void* w, int in, int out, int n) {
    return herd_imma_has_u4_gdn_scale_wo(w, in, out, n);
}
#ifndef MISSING_PROBE
namespace herd::grouped_moe {
@STAGED_PROBE@
}
using gm::herd_imma_has_staged_gdn_wo_r2;
#else
extern "C" bool herd_imma_has_staged_gdn_wo_r2(const void*) noexcept __attribute__((weak));
#endif
namespace herd::leapquant {
constexpr int kHeadDim=128;
void leap_q4_gdn_raw_fp16_state_only_staged_r2(
    const float* x, const float* dc, const float* sh, float* s, float* y, float* ss,
    int keys, float eps, void* st, float* snap, std::size_t stride, unsigned mask) {
    assert(launches++ == 0 && x==qkv && dc==alpha && sh==beta && s==state);
    assert(y==raw && ss==proj && keys==engine.k_heads_ && eps==engine.rms_eps_ && st==&stream);
    assert(snap==snap_ptr && stride==engine.rec_n_ && mask==engine.snap_bits_);
    std::puts("state");
}
}
#ifndef MISSING_WO
extern "C" bool herd_imma_staged_gdn_wo_r2(
    const void* wo, float scale, const float* x, const float* ss, const float* w,
    const float* z, std::size_t stride, bool gate_mode, float* out, float eps,
    void* scratch, void* st) noexcept {
    assert(launches++ == 1 && wo==&weight && scale==.375f && x==raw && ss==proj && w==norm);
    assert(z==gate+engine.conv_dim_ && stride==std::size_t(engine.conv_dim_+4096));
    assert(sigmoid==gate_mode && out==ao && eps==engine.rms_eps_ && scratch==codes && st==&stream);
    std::puts("wo");
    return !reject;
}
#else
extern "C" bool herd_imma_staged_gdn_wo_r2(
    const void*, float, const float*, const float*, const float*, const float*,
    std::size_t, bool, float*, float, void*, void*) noexcept __attribute__((weak));
#endif
'''

MAIN = r'''
int main(int argc, char** argv) {
    std::setbuf(stdout, nullptr);
    Qwen4::Block b;
    float* current = state;
    snap_ptr = snaps;
    void* quant = nullptr;
    bool int8 = false;
    int rows = 2;
    const auto is = [&](const char* name) { return argc==2 && !std::strcmp(argv[1], name); };
    if (is("one")) rows=1;
    if (is("tree")) rows=3;
    if (is("batch")) rows=8;
    if (is("int8")) int8=true;
    if (is("quantized")) quant=codes;
    if (is("dump")) engine.opt_.dump=true;
    if (is("few_rows")) engine.rows_=1;
    if (is("short_buffer")) engine.buf_rows_=1;
    if (is("no_stream")) engine.st_=nullptr;
    if (is("wrong_w")) b.wo.n_out=1024;
    if (is("missing_w")) registered=false;
    if (is("null_w")) b.wo.p=nullptr;
    if (is("null_base")) meta.base=nullptr;
    if (is("tp2")) tp2=true;
    if (is("smooth")) meta.smooth_off=16;
    if (is("asym")) meta.asym_group=64;
    if (is("u3")) meta.is_u3=true;
    if (is("wrong_in")) meta.n_in=2048;
    if (is("wrong_out")) meta.n_out=1024;
    if (is("pad2048")) meta.n_out_padded=2048;
    if (is("pad2112")) meta.n_out_padded=2112;
    if (is("pad1984")) meta.n_out_padded=1984;
    if (is("keys3")) engine.k_heads_=3;
    if (is("keys0")) engine.k_heads_=0;
    if (is("keys64")) engine.k_heads_=64;
    if (is("keys8")) {engine.k_heads_=8; engine.conv_dim_=6144; sigmoid=false;}
    if (is("v16")) engine.v_heads_=16;
    if (is("dim64")) engine.s_dim_=64;
    if (is("null_state")) current=nullptr;
    if (is("bad_state")) current=state+1;
    if (is("bad_scratch")) engine.q8_=codes+1;
    if (is("null_proj")) engine.proj_=nullptr;
    if (is("proj_codes")) engine.proj_=codes;
    if (is("raw_proj")) engine.gated_=proj;
    if (is("proj_qkv")) engine.proj_=qkv;
    if (is("raw_codes")) engine.q8_=raw;
    if (is("state_snap")) snap_ptr=state;
    if (is("bad_gate")) engine.qkv_gate_=gate+1;
    if (is("no_snap")) {engine.snap_bits_=0; snap_ptr=nullptr;}
    if (is("second_only")) engine.snap_bits_=2;
    if (is("no_storage")) snap_ptr=nullptr;
    if (is("bad_stride")) engine.rec_n_++;
    if (is("bad_snap")) snap_ptr=snaps+1;
    if (is("reject")) reject=true;
    bool ok = musa_try_staged_gdn_r2(&engine, b, rows, int8, quant, current, snap_ptr, sigmoid);
    std::puts(ok ? "complete" : "fallback");
}
'''


def no_core():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


class DispatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = (host.GDN.parent / 'seams_qwen4.cpp').read_text()
        methods = ('musa_gdn_head32_staged_r2_enabled', 'musa_try_staged_gdn_r2')
        grouped = host.GDN.parents[2] / 'grouped-moe' / 'src'
        seams = (grouped / 'seams.cpp').read_text()
        experts = (grouped / 'imma_u4_experts.hip').read_text()
        generic = ('resolve_u4_gdn_scale_wo', 'herd_imma_has_u4_gdn_scale_wo')
        staged = ('resolve_staged_gdn_wo_r2', 'herd_imma_has_staged_gdn_wo_r2')
        harness = HARNESS.replace('@GENERIC_PROBE@', '\n'.join(host.function(seams, m) for m in generic))
        harness = harness.replace('@STAGED_PROBE@', '\n'.join(host.function(experts, m) for m in staged))
        unit = '\n'.join([harness, *(host.function(src, m) for m in methods), MAIN])
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.work = Path(temp.name)
        for name, flags in [('normal', []), ('missing', ['-DMISSING_WO']), ('probe', ['-DMISSING_PROBE'])]:
            subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++20', '-O2', *flags,
                            '-I', str(grouped),
                            '-fsanitize=undefined', '-fno-sanitize-recover=all',
                            '-x', 'c++', '-', '-o', str(cls.work / name)],
                           input=unit, text=True, check=True)

    def invoke(self, case='valid', value='1', exe='normal', *, abort=False):
        env = os.environ.copy()
        env.pop(SWITCH, None)
        if value is not None:
            env[SWITCH] = value
        p = subprocess.run([str(self.work / exe), case], env=env, text=True,
                           capture_output=True, timeout=5, preexec_fn=no_core)
        self.assertEqual(p.returncode, -signal.SIGABRT if abort else 0, p.stderr)
        if abort:
            self.assertTrue(p.stderr)
        return p.stdout.splitlines()

    def test_exact_switch(self):
        for v in (None, '', '0'):
            with self.subTest(value=v):
                self.assertEqual(self.invoke(value=v), ['fallback'])
        for v in ('01', '2', '1 ', 'true'):
            with self.subTest(value=v):
                self.assertEqual(self.invoke(value=v, abort=True), [])

    def test_launch_pair(self):
        for case in ('valid', 'keys8', 'no_snap', 'second_only'):
            with self.subTest(case=case):
                self.assertEqual(self.invoke(case), ['state', 'wo', 'complete'])

    def test_no_partial_state_on_fallback(self):
        for case in ('one', 'tree', 'batch', 'int8', 'quantized', 'wrong_w', 'missing_w',
                     'keys0', 'keys3', 'keys64', 'v16', 'dim64', 'null_state', 'bad_state', 'bad_scratch',
                     'proj_qkv', 'raw_codes', 'state_snap', 'bad_gate', 'dump', 'few_rows', 'short_buffer', 'no_stream',
                     'null_proj', 'proj_codes', 'raw_proj', 'no_storage', 'bad_stride', 'bad_snap'):
            with self.subTest(case=case):
                self.assertEqual(self.invoke(case), ['fallback'])

    def test_registered_meta_before_state(self):
        for case in ('valid', 'pad2048'):
            with self.subTest(case=case):
                self.assertEqual(self.invoke(case), ['state', 'wo', 'complete'])
        for case in ('pad2112', 'pad1984', 'null_w', 'missing_w', 'null_base', 'tp2',
                     'u3', 'smooth', 'asym', 'wrong_in', 'wrong_out'):
            with self.subTest(case=case):
                self.assertEqual(self.invoke(case), ['fallback'])

    def test_missing_provider_fails_before_state_only_when_eligible(self):
        for exe in ('missing', 'probe'):
            with self.subTest(exe=exe):
                self.assertEqual(self.invoke(exe=exe, abort=True), [])
                self.assertEqual(self.invoke('missing_w', exe=exe), ['fallback'])
                self.assertEqual(self.invoke(value='0', exe=exe), ['fallback'])

    def test_rejection_after_update_is_not_replayed(self):
        self.assertEqual(self.invoke('reject', abort=True), ['state', 'wo'])


if __name__ == '__main__':
    unittest.main()
