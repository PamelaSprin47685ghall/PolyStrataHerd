"""Apply narrowly checked substitutions to build-directory copies of upstream TUs."""
import sys
from pathlib import Path

src, dst = map(Path, sys.argv[1:])
text = '#include "k_blocks.h"\n' + ('#include "marlin_index.h"\n' if src.name == 'vit_gpu.cu' else '') + src.read_text()


def replace(old, new):
    global text
    if text.count(old) != 1:
        raise ValueError(f'{src}: expected exactly one seam: {old!r}')
    text = text.replace(old, new, 1)


if src.name == 'gguf_lite.cpp':
    replace('    switch (type) {\n        case GT_F32:', '''    if (const int bytes = vision_q4km::block_bytes(type)) {
        return row % vision_q4km::block_values == 0 ? (uint64_t) (nelem / vision_q4km::block_values) * bytes : 0;
    }
    switch (type) {
        case GT_F32:''')
    replace('Q5_0 and Q5_1 are)', 'Q5_0, Q5_1, Q4_K and Q6_K are)')
    replace('    } else {   // blocks of 32', '''    } else if (const int packed_bytes = vision_q4km::block_bytes(t.type)) {
        constexpr int width = vision_q4km::block_values;
        for (int64_t b = 0; b < n / width; ++b)
            for (int i = 0; i < width; ++i)
                dst[b * width + i] = vision_q4km::value(raw.data() + b * packed_bytes, i, t.type, gguf_f16_to_f32);
    } else {   // blocks of 32''')
elif src.name == 'vit_gpu.cu':
    replace('    bool is_q8 = false;', '''    struct MarlinPart { uint8_t* weights; uint16_t* scales; int kp, np, n; };
    std::vector<MarlinPart> marlin;
    struct PackedPart { uint32_t type; int rows; size_t offset; };
    std::vector<PackedPart> packed;
    bool is_q8 = false;''')
    replace('// ---- host side ----', '''#include "packed_kernel.cuh"
#include "marlin_kernels.cuh"

// ---- host side ----''')
    replace('        if (h_pin) { (void) cudaFreeHost(h_pin); h_pin = nullptr; h_pin_elems = 0; }\n        for (void* p : allocs)', '''        if (marlin_a) cudaFree(marlin_a);
        if (marlin_c) cudaFree(marlin_c);
        if (marlin_locks) cudaFree(marlin_locks);
        if (h_pin) { (void) cudaFreeHost(h_pin); h_pin = nullptr; h_pin_elems = 0; }
        for (void* p : allocs)''')
    replace('    bool upload_matrix(DevW& w, const Gguf& gg, const std::vector', '''#include "packed_upload.inc"
#include "marlin_upload.inc"

    bool upload_matrix(DevW& w, const Gguf& gg, const std::vector''')
    replace('        std::vector<unsigned char> raw(n * 2);', '''        if (const char* sidecar = std::getenv("STRATA_VIT_MARLIN"); sidecar && *sidecar) {
            int selected = marlin_select(gg, ts, err);
            if (selected < 0) return false;
            if (selected) return marlin_upload(w, ts, err);
        }
        if (std::all_of(ts.begin(), ts.end(), [](const GgufTensorInfo* t) { return vision_q4km::block_bytes(t->type) != 0; }))
            return upload_packed(w, gg, ts, err);
        std::vector<unsigned char> raw(n * 2);''')
    replace('                at += (size_t) t->nelem() * 2;', '''                at += (size_t) t->nbytes;  // all_f16: only native F16 is copied as stored''')
    replace('                if (!gg.read_f32(*t, f.data() + at, err)) return false;', '''                // Mixed types (including Q8_0 and K-quants) decode from each
                // tensor's own nbytes into contiguous float elements first.
                if (!gg.read_f32(*t, f.data() + at, err)) return false;''')
    replace('        const size_t n = (size_t) t->nelem();\n        std::vector<unsigned char> raw;', '''        // The large Inkling FFN pair dominates small-image dequant bandwidth.
        // Decode these once at load; QKV, attention output, and both mergers
        // still stay compressed and use a shared single-matrix workspace.
        if (const char* sidecar = std::getenv("STRATA_VIT_MARLIN"); sidecar && *sidecar) {
            int selected = marlin_select(gg, {t}, err);
            if (selected < 0) return false;
            if (selected) return marlin_upload(w, {t}, err);
        }
        const bool large_inkling_ffn = g.inkling() && name.rfind("v.blk.", 0) == 0 &&
            (name.find(".ffn_up.weight") != std::string::npos || name.find(".ffn_down.weight") != std::string::npos);
        if (vision_q4km::block_bytes(t->type) && !large_inkling_ffn)
            return upload_packed(w, gg, {t}, err);
        const size_t n = (size_t) t->nelem();
        std::vector<unsigned char> raw;''')
    replace('''            if (!m.gemm(L.qkv, a16, rows, m.d_y, VitGpuImpl::dtype(L.qkv.kind), err)) return false;
            k_qkv_rope<<<rows, 256>>>(m.d_y, L.qkv_b, r0, nbx, H, HD, theta_scale, kq_scale, m.d_q16, m.d_k16, m.d_v16);''', '''            if (L.qkv.marlin.size() == 1 && L.qkv.marlin[0].n == 3 * D && L.qkv.marlin[0].np == 3 * D) {
                if (!m.gemm_marlin(L.qkv, a16, rows, m.d_y, err, nullptr, nullptr, false, true)) return false;
                marlin_qwen_qkv<<<rows, 256>>>(m.marlin_c, L.qkv_b, r0, nbx, H, HD, theta_scale, kq_scale, m.d_q16, m.d_k16, m.d_v16);
            } else {
                if (!m.gemm(L.qkv, a16, rows, m.d_y, VitGpuImpl::dtype(L.qkv.kind), err)) return false;
                k_qkv_rope<<<rows, 256>>>(m.d_y, L.qkv_b, r0, nbx, H, HD, theta_scale, kq_scale, m.d_q16, m.d_k16, m.d_v16);
            }''')
    replace('''            if (!gemm(L.qkv, a16, rn, d_y, dtype(L.qkv.kind), err)) return false;
            k_ink_qkv<<<rn, 256>>>(d_y, L.qkv_b, r0, pw, H, HD, theta_scale, qscale, d_q16, d_k16, d_v16);''', '''            if (L.qkv.marlin.size() == 1 && L.qkv.marlin[0].n == 3 * D && L.qkv.marlin[0].np == 3 * D) {
                if (!gemm_marlin(L.qkv, a16, rn, d_y, err, nullptr, nullptr, false, true)) return false;
                marlin_ink_qkv<<<rn, 256>>>(marlin_c, L.qkv_b, r0, pw, H, HD, theta_scale, qscale, d_q16, d_k16, d_v16);
            } else {
                if (!gemm(L.qkv, a16, rn, d_y, dtype(L.qkv.kind), err)) return false;
                k_ink_qkv<<<rn, 256>>>(d_y, L.qkv_b, r0, pw, H, HD, theta_scale, qscale, d_q16, d_k16, d_v16);
            }''')
    replace('''            if (!m.gemm(L.up, a16, rows, m.d_y, VitGpuImpl::dtype(L.up.kind), err)) return false;
            k_bias_gelu_cast<<<rows, 256>>>(m.d_y, L.up_b, F, m.d_f16, (int) L.down.kind);''', '''            if (!L.up.marlin.empty() && (L.down.kind == K_F16 || L.down.kind == K_HF)) {
                if (!m.gemm_marlin(L.up, a16, rows, m.d_y, err, L.up_b, m.d_f16, false)) return false;
            } else {
                if (!m.gemm(L.up, a16, rows, m.d_y, VitGpuImpl::dtype(L.up.kind), err)) return false;
                k_bias_gelu_cast<<<rows, 256>>>(m.d_y, L.up_b, F, m.d_f16, (int) L.down.kind);
            }''')
    replace('''            if (!gemm(L.up, a16, rn, d_y, dtype(L.up.kind), err)) return false;
            k_bias_gelu_erf_cast<<<rn, 256>>>(d_y, L.up_b, F, d_f16, (int) L.down.kind);''', '''            if (!L.up.marlin.empty() && (L.down.kind == K_F16 || L.down.kind == K_HF)) {
                if (!gemm_marlin(L.up, a16, rn, d_y, err, L.up_b, d_f16, true)) return false;
            } else {
                if (!gemm(L.up, a16, rn, d_y, dtype(L.up.kind), err)) return false;
                k_bias_gelu_erf_cast<<<rn, 256>>>(d_y, L.up_b, F, d_f16, (int) L.down.kind);
            }''')
    replace('        const void* wp = w.p;\n        if (w.is_q8)', '''        if (!w.marlin.empty()) return gemm_marlin(w, A, M, static_cast<float*>(y), err);
        if (!w.packed.empty()) return gemm_packed(w, A, M, static_cast<float*>(y), err);
        const void* wp = w.p;
        if (w.is_q8)''')
else:
    raise ValueError(f'not a vision overlay input: {src}')

dst.parent.mkdir(parents=True, exist_ok=True)
if not dst.exists() or dst.read_text() != text:
    dst.write_text(text)
