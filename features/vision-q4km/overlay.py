"""Apply narrowly checked substitutions to build-directory copies of upstream TUs."""
import sys
from pathlib import Path

src, dst = map(Path, sys.argv[1:])
text = '#include "k_blocks.h"\n' + src.read_text()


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
    replace('    bool is_q8 = false;', '''    struct PackedPart { uint32_t type; int rows; size_t offset; };
    std::vector<PackedPart> packed;
    bool is_q8 = false;''')
    replace('// ---- host side ----', '''#include "packed_kernel.cuh"

// ---- host side ----''')
    replace('    bool upload_matrix(DevW& w, const Gguf& gg, const std::vector', '''#include "packed_upload.inc"

    bool upload_matrix(DevW& w, const Gguf& gg, const std::vector''')
    replace('        std::vector<unsigned char> raw(n * 2);', '''        if (std::all_of(ts.begin(), ts.end(), [](const GgufTensorInfo* t) { return vision_q4km::block_bytes(t->type) != 0; }))
            return upload_packed(w, gg, ts, err);
        std::vector<unsigned char> raw(n * 2);''')
    replace('                at += (size_t) t->nelem() * 2;', '''                at += (size_t) t->nbytes;  // all_f16: only native F16 is copied as stored''')
    replace('                if (!gg.read_f32(*t, f.data() + at, err)) return false;', '''                // Mixed types (including Q8_0 and K-quants) decode from each
                // tensor's own nbytes into contiguous float elements first.
                if (!gg.read_f32(*t, f.data() + at, err)) return false;''')
    replace('        const size_t n = (size_t) t->nelem();\n        std::vector<unsigned char> raw;', '''        if (vision_q4km::block_bytes(t->type)) return upload_packed(w, gg, {t}, err);
        const size_t n = (size_t) t->nelem();
        std::vector<unsigned char> raw;''')
    replace('        const void* wp = w.p;\n        if (w.is_q8)', '''        if (!w.packed.empty()) return gemm_packed(w, A, M, static_cast<float*>(y), err);
        const void* wp = w.p;
        if (w.is_q8)''')
else:
    raise ValueError(f'not a vision overlay input: {src}')

dst.parent.mkdir(parents=True, exist_ok=True)
if not dst.exists() or dst.read_text() != text:
    dst.write_text(text)
