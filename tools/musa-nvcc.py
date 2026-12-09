#!/usr/bin/env python3
"""CMake CUDA compiler wrapper translating nvcc invocations to MUSA mcc (mp_21)."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMPAT_INC = ROOT / "features" / "musa-compat" / "include"
MUSA_HOME = Path(os.environ.get("MUSA_HOME", "/usr/local/musa"))
MCC = str(MUSA_HOME / "bin" / "mcc")
XML2_SHIM_DIR = Path(os.environ.get("HERD_MUSA_XML2_DIR", "/tmp/herd_musa_xml2"))


def ensure_runtime_env() -> dict[str, str]:
    XML2_SHIM_DIR.mkdir(parents=True, exist_ok=True)
    shim = XML2_SHIM_DIR / "libxml2.so.2"
    target = Path("/usr/lib/libxml2.so.16")
    if not shim.exists() and target.exists():
        shim.symlink_to(target)
    env = os.environ.copy()
    ld_parts = [str(XML2_SHIM_DIR), str(MUSA_HOME / "lib")]
    if env.get("LD_LIBRARY_PATH"):
        ld_parts.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(ld_parts)
    return env


def emit_nvcc_probe_lines(is_compile_probe: bool = False) -> None:
    musa_inc = MUSA_HOME / "include"
    musa_lib = MUSA_HOME / "lib"
    libs_str = f'"-L{musa_lib}" "-L/usr/lib/musa" -lmusart -lmusa -lmublas -ldl'
    lines = [
        "#$ _SPACE_= ",
        "#$ CUDART_VERSION=12000",
        f"#$ TOP={MUSA_HOME}",
        f"#$ NVVMIR_LIBRARY_DIR={MUSA_HOME}/nvvm/libdevice",
        "#$ PATH=/usr/bin:/bin",
        f'#$ INCLUDES="-I{COMPAT_INC}" "-I{musa_inc}"',
        f"#$ LIBRARIES=  {libs_str}",
    ]
    if is_compile_probe:
        lines.extend([
            "#$ ptxas -arch compute_80",
            f"#$ /usr/bin/g++ -o a.out {libs_str}",
        ])
    for line in lines:
        print(line, flush=True)


def main() -> int:
    argv = sys.argv[1:]
    if argv == ["--version"] or argv == ["-V"]:
        print("nvcc: NVIDIA (R) Cuda compiler driver")
        print("Copyright (c) 2005-2023 NVIDIA Corporation")
        print("Built on Mon_Apr__3_17:16:06_PDT_2023")
        print("Cuda compilation tools, release 12.0, V12.0.140")
        print("Build cuda_12.0.r12.0/compiler.32673712_0")
        return 0
    if argv == ["-v", "__cmake_determine_cuda"]:
        emit_nvcc_probe_lines(is_compile_probe=False)
        return 0

    skip_next_flags = {
        "-ccbin", "--compiler-bindir", "-arch", "--gpu-architecture",
        "-code", "--gpu-code", "-gencode", "--generate-code",
        "-Xptxas", "--ptxas-options", "-Xnvlink", "--nvlink-options",
        "--diag_suppress", "-diag-suppress", "-cudart", "--cudart",
        "-rdc", "--relocatable-device-code", "-maxrregcount", "--maxrregcount",
        "-x", "-keep-dir", "--keep-dir",
    }
    drop_prefix_flags = (
        "-arch=", "--gpu-architecture=", "-code=", "--gpu-code=",
        "-gencode=", "--generate-code=", "--diag_suppress=", "-diag-suppress=",
        "-cudart=", "--cudart=", "-rdc=", "--relocatable-device-code=",
        "-maxrregcount=", "--maxrregcount=", "-Xptxas=", "--ptxas-options=",
        "-ccbin=", "--compiler-bindir=", "-Werror=", "-keep-dir=", "--keep-dir=",
    )
    drop_exact_flags = {
        "-forward-unknown-to-host-compiler", "--forward-unknown-to-host-compiler",
        "--expt-relaxed-constexpr", "--expt-extended-lambda", "-extended-lambda",
        "--extended-lambda", "--use_fast_math", "-use_fast_math",
        "-Wno-deprecated-gpu-targets", "--Wno-deprecated-gpu-targets",
        "-lineinfo", "--generate-line-info", "--resource-usage",
        "-dlink", "--device-link", "-keep", "--keep", "-dryrun", "--dryrun",
        "-v", "--verbose", "--objdir-as-tempdir", "-objdir-as-tempdir",
    }
    drop_libs = {
        "-lcudart", "-lcudart_static", "-lcublas", "-lcublas_static",
        "-lcublasLt", "-lcublasLt_static", "-lculibos", "-lnvToolsExt",
        "-lcudadevrt", "-lcuda",
    }

    has_compile_only = False
    has_preprocess = False
    has_dlink = False
    has_verbose_probe = "-v" in argv or "--verbose" in argv
    is_cmake_id_probe = any("CMakeCUDACompilerId" in a for a in argv)
    out_file: str | None = None
    dep_file: str | None = None
    out_args: list[str] = []
    temp_rewrites: list[tuple[Path, Path]] = []
    extra_include_dirs: list[str] = []

    def maybe_rewrite_cu(cu_path_str: str) -> str:
        if is_cmake_id_probe:
            return cu_path_str
        p = Path(cu_path_str).resolve()
        try:
            text = p.read_text(encoding="utf-8", errors="surrogateescape")
        except OSError:
            return cu_path_str
        rewritten = text
        if "__shared__ alignas(" in rewritten:
            rewritten = re.sub(
                r"__shared__\s+alignas\(([^)]+)\)",
                r"alignas(\1) __shared__",
                rewritten,
            )
        if "#define STRATA_Q81_FASTMATH_DIV" in rewritten:
            rewritten = rewritten.replace(
                "#define STRATA_Q81_FASTMATH_DIV",
                "// #define STRATA_Q81_FASTMATH_DIV (disabled on MUSA)",
            )
        if p.name == "kernels_dsv4.cu":
            rewritten = (
                "#include <cstdio>\n#include <string>\n"
                "namespace { template <typename T> inline std::string herd_musa_to_string(T v) {"
                " char b[64]; std::snprintf(b, sizeof(b), \"%lld\", static_cast<long long>(v)); return b; } }\n"
                + rewritten.replace(
                    "constexpr int SELECT_THREADS = 1024;",
                    "constexpr int SELECT_THREADS = 512;",
                    1,
                ).replace("std::to_string(", "herd_musa_to_string(")
            )
        elif p.name == "dense_i8_tc.cu":
            rewritten = rewritten.replace(
                "return current_cc() >= 75;",
                "return false;",
                1,
            )
        elif p.name == "verify_kernels.cu":
            rewritten = rewritten.replace(
                'asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));',
                "t = (unsigned long long) clock64();",
            ).replace(
                'for (unsigned long long o = 0; o < len; o += 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(a + o));',
                "(void) a; (void) len;",
            )
        elif p.name == "fused_gr.cu":
            rewritten = (
                rewritten.replace(
                    "#if defined(__HIPCC__)\n    return *p;   // (PTX does not exist on HIP; the plain load)",
                    "#if defined(__HIPCC__) || defined(__MUSA_BUILD__)\n    return *p;   // (PTX does not exist on HIP/MUSA; the plain load)",
                    1,
                )
                .replace(
                    "constexpr bool kDownDynXn = (size_t) D * 4 + 512 > 48 * 1024;",
                    "constexpr bool kDownDynXn = true;",
                    1,
                )
                .replace(
                    "bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {\n"
                    "    return n_embd == N && hc == HC && hc_lr == LR;\n"
                    "}",
                    "bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {\n"
                    "    (void) n_embd; (void) hc; (void) hc_lr;\n"
                    "    return false;  // mp_21 shared memory cap is 28672 B (< 40 KB xn tile)\n"
                    "}",
                    1,
                )
            )
        elif p.name == "native_mmvq.cu":
            rewritten = (
                rewritten.replace(
                    '__device__ __forceinline__ int ldg_nc_u16(const void* p) { unsigned v; asm volatile("ld.global.nc.u16 %0, [%1];" : "=r"(v) : "l"(p)); return int(v); }',
                    "__device__ __forceinline__ int ldg_nc_u16(const void* p) { return int(*static_cast<const uint16_t*>(p)); }",
                    1,
                )
                .replace(
                    '__device__ __forceinline__ int ldg_nc_s8(const void* p) { int v; asm volatile("ld.global.nc.s8 %0, [%1];" : "=r"(v) : "l"(p)); return v; }',
                    "__device__ __forceinline__ int ldg_nc_s8(const void* p) { return int(*static_cast<const int8_t*>(p)); }",
                    1,
                )
                .replace(
                    '__device__ __forceinline__ int ldg_nc_u8(const void* p) { unsigned v; asm volatile("ld.global.nc.u8 %0, [%1];" : "=r"(v) : "l"(p)); return int(v); }',
                    "__device__ __forceinline__ int ldg_nc_u8(const void* p) { return int(*static_cast<const uint8_t*>(p)); }",
                    1,
                )
                .replace(
                    '__device__ __forceinline__ int ldg_nc_s32(const void* p) { int v; asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }',
                    "__device__ __forceinline__ int ldg_nc_s32(const void* p) { return *static_cast<const int*>(p); }",
                    1,
                )
                .replace(
                    'asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(r) : "r"(k), "r"(stride), "l"(base));',
                    "r = static_cast<const char*>(base) + (size_t) (unsigned) k * (size_t) (unsigned) stride;",
                    1,
                )
                .replace(
                    "if constexpr (I::HAS_PF && NOUT == NC) {",
                    "if constexpr (false && I::HAS_PF && NOUT == NC) {",
                    1,
                )
                .replace(
                    "#define STRATA_Q8P_LOAD(p) __ldcs(p)",
                    "#define STRATA_Q8P_LOAD(p) (*(p))",
                    1,
                )
            )
        elif p.name == "qwen4.cu":
            rewritten = rewritten.replace(
                "if (m) __stcs(m + i, nv);",
                "if (m) m[i] = nv;",
                1,
            )
        elif p.name == "inkling2.cu":
            rewritten = (
                rewritten.replace(
                    "#if defined(__HIPCC__)\n"
                    "// HIP has __ldcs and __ldcg for halves only.  The DSpark screen's are cache hints (a copy's words read once, the\n"
                    "// tiles' candidates from earlier launches), so on HIP they are plain loads.\n"
                    "template <typename T> __device__ __forceinline__ T __ldcs(const T* p) { return *p; }\n"
                    "template <typename T> __device__ __forceinline__ T __ldcg(const T* p) { return *p; }\n"
                    "#endif",
                    "#if defined(__HIPCC__)\n"
                    "template <typename T> __device__ __forceinline__ T __ldcs(const T* p) { return *p; }\n"
                    "template <typename T> __device__ __forceinline__ T __ldcg(const T* p) { return *p; }\n"
                    "#elif defined(__MUSA_BUILD__)\n"
                    "#define __ldcs(p) (*(p))\n"
                    "#define __ldcg(p) (*(p))\n"
                    "#endif",
                    1,
                )
                .replace(
                    "    __shared__ float sv[256][kD2TopK + 1];\n"
                    "    __shared__ int si[256][kD2TopK + 1];\n",
                    "",
                    1,
                )
                .replace(
                    "#pragma unroll\n"
                    "    for (int j = 0; j < kD2TopK; ++j) sv[tid][j] = lv[j], si[tid][j] = li[j];\n",
                    "",
                    1,
                )
                .replace(
                    "        float v = head < kD2TopK ? sv[tid][head] : -INFINITY;\n"
                    "        int id = head < kD2TopK ? si[tid][head] : 0x7fffffff;",
                    "        float v = -INFINITY;\n"
                    "        int id = 0x7fffffff;\n"
                    "#pragma unroll\n"
                    "        for (int j = 0; j < kD2TopK; ++j) {\n"
                    "            if (j == head) { v = lv[j]; id = li[j]; }\n"
                    "        }",
                    1,
                )
            )
        elif p.name == "sampler.cu":
            rewritten = rewritten.replace(
                "constexpr int kSplitWarps = 4;",
                "constexpr int kSplitWarps = 8;",
                1,
            ).replace(
                "constexpr int kSplitMaxBlocks = 64;",
                "constexpr int kSplitMaxBlocks = 32;",
                1,
            )
        elif p.name == "basinkv.cu":
            rewritten = rewritten.replace(
                "constexpr int32_t kMaxSparseSlots = 2048;",
                "constexpr int32_t kMaxSparseSlots = 1024;",
                1,
            )
        elif p.name == "kernels.cu":
            rewritten = (
                rewritten.replace(
                    "constexpr int VALUE_DIMS = 32, VALUE_SHARES = 32, VALUE_QUERIES = 8;",
                    "constexpr int VALUE_DIMS = 32, VALUE_SHARES = 16, VALUE_QUERIES = 8;",
                    1,
                )
                .replace(
                    "constexpr int IDX_DIM = 128, IDX_TILE = 32, IDX_WARPS = 8, IDX_SELECT = 1024;",
                    "constexpr int IDX_DIM = 128, IDX_TILE = 32, IDX_WARPS = 8, IDX_SELECT = 512;",
                    1,
                )
                .replace(
                    "    __shared__ float sums[WARPS][G][DIM];\n"
                    "#pragma unroll\n"
                    "    for (int i = 0; i < G; ++i)\n"
                    "#pragma unroll\n"
                    "        for (int u = 0; u < VALS; ++u) sums[w][i][VALS * lane + u] = o[i][u];\n"
                    "    __syncthreads();\n"
                    "    float r[VALS];\n"
                    "#pragma unroll\n"
                    "    for (int u = 0; u < VALS; ++u) r[u] = 0.0f;\n"
                    "#pragma unroll\n"
                    "    for (int k = 0; k < WARPS; ++k)\n"
                    "#pragma unroll\n"
                    "        for (int u = 0; u < VALS; ++u) r[u] += sums[k][w][VALS * lane + u];",
                    "    __shared__ float sums[WARPS][DIM];\n"
                    "    float r[VALS];\n"
                    "#pragma unroll\n"
                    "    for (int u = 0; u < VALS; ++u) r[u] = 0.0f;\n"
                    "    for (int i = 0; i < G; ++i) {\n"
                    "#pragma unroll\n"
                    "        for (int u = 0; u < VALS; ++u) sums[w][VALS * lane + u] = o[i][u];\n"
                    "        __syncthreads();\n"
                    "        if (w == i) {\n"
                    "#pragma unroll\n"
                    "            for (int k = 0; k < WARPS; ++k)\n"
                    "#pragma unroll\n"
                    "                for (int u = 0; u < VALS; ++u) r[u] += sums[k][VALS * lane + u];\n"
                    "        }\n"
                    "        __syncthreads();\n"
                    "    }",
                    1,
                )
            )
        elif p.name == "dflash2.cu":
            helper = (
                "__device__ __forceinline__ void musa_st_f4_h4(half* dst, float4 v) {\n"
                "    *reinterpret_cast<half2*>(dst) = __float22half2_rn(make_float2(v.x, v.y));\n"
                "    *reinterpret_cast<half2*>(dst + 2) = __float22half2_rn(make_float2(v.z, v.w));\n"
                "}\n"
                "__device__ __forceinline__ float4 musa_ld_h4_f4(const half* src) {\n"
                "    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(src));\n"
                "    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(src + 2));\n"
                "    return make_float4(f0.x, f0.y, f1.x, f1.y);\n"
                "}\n"
            )
            rewritten = (
                rewritten.replace(
                    "constexpr int AS = 132;",
                    helper + "constexpr int AS = 132;",
                    1,
                )
                .replace(
                    "    __shared__ __align__(16) float Qs[32 * AS];\n"
                    "    __shared__ __align__(16) float Ks[32 * AS];",
                    "    __shared__ __align__(16) half Qs[32 * AS];\n"
                    "    __shared__ __align__(16) half Ks[32 * AS];",
                    1,
                )
                .replace(
                    "*reinterpret_cast<float4*>(&Qs[a * AS + d4 * 4]) = v;",
                    "musa_st_f4_h4(&Qs[a * AS + d4 * 4], v);",
                    1,
                )
                .replace(
                    "*reinterpret_cast<float4*>(&Ks[t * AS + d4 * 4]) = reg[u];",
                    "musa_st_f4_h4(&Ks[t * AS + d4 * 4], reg[u]);",
                    1,
                )
                .replace(
                    "qv[i] = *reinterpret_cast<const float4*>(&Qs[(qg * 4 + i) * AS + d]);",
                    "qv[i] = musa_ld_h4_f4(&Qs[(qg * 4 + i) * AS + d]);",
                    1,
                )
                .replace(
                    "kv[j] = *reinterpret_cast<const float4*>(&Ks[(kg * 4 + j) * AS + d]);",
                    "kv[j] = musa_ld_h4_f4(&Ks[(kg * 4 + j) * AS + d]);",
                    1,
                )
                .replace(
                    "const float4 va = *reinterpret_cast<const float4*>(&Ks[t * AS + dg_pv * 8]);\n"
                    "                const float4 vb = *reinterpret_cast<const float4*>(&Ks[t * AS + dg_pv * 8 + 4]);",
                    "const float4 va = musa_ld_h4_f4(&Ks[t * AS + dg_pv * 8]);\n"
                    "                const float4 vb = musa_ld_h4_f4(&Ks[t * AS + dg_pv * 8 + 4]);",
                    1,
                )
            )
        elif p.name == "dflash2_poly.cu":
            helper = (
                "__device__ __forceinline__ void musa_st_f4_h4(half* dst, float4 v) {\n"
                "    *reinterpret_cast<half2*>(dst) = __float22half2_rn(make_float2(v.x, v.y));\n"
                "    *reinterpret_cast<half2*>(dst + 2) = __float22half2_rn(make_float2(v.z, v.w));\n"
                "}\n"
                "__device__ __forceinline__ float4 musa_ld_h4_f4(const half* src) {\n"
                "    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(src));\n"
                "    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(src + 2));\n"
                "    return make_float4(f0.x, f0.y, f1.x, f1.y);\n"
                "}\n"
            )
            rewritten = (
                "#include <cstdio>\n#include <string>\n"
                "namespace { template <typename T> inline std::string herd_musa_to_string(T v) {"
                " char b[64]; std::snprintf(b, sizeof(b), \"%lld\", static_cast<long long>(v)); return b; } }\n"
                + rewritten.replace("std::to_string(", "herd_musa_to_string(")
                .replace(
                    "__global__ void __launch_bounds__(128) attn_part_f32_kernel(",
                    helper + "__global__ void __launch_bounds__(128) attn_part_f32_kernel(",
                    1,
                )
                .replace(
                    "    __shared__ __align__(16) float Qs[32 * AS_F32];\n"
                    "    __shared__ __align__(16) float Ks[32 * AS_F32];",
                    "    __shared__ __align__(16) half Qs[32 * AS_F32];\n"
                    "    __shared__ __align__(16) half Ks[32 * AS_F32];",
                    1,
                )
                .replace(
                    "*reinterpret_cast<float4*>(&Qs[a * AS_F32 + d4 * 4]) = v;",
                    "musa_st_f4_h4(&Qs[a * AS_F32 + d4 * 4], v);",
                    1,
                )
                .replace(
                    "*reinterpret_cast<float4*>(&Ks[t * AS_F32 + d4 * 4]) = reg[u];",
                    "musa_st_f4_h4(&Ks[t * AS_F32 + d4 * 4], reg[u]);",
                    1,
                )
                .replace(
                    "qv[i] = *reinterpret_cast<const float4*>(&Qs[(qg * 4 + i) * AS_F32 + d]);",
                    "qv[i] = musa_ld_h4_f4(&Qs[(qg * 4 + i) * AS_F32 + d]);",
                    1,
                )
                .replace(
                    "kv[j] = *reinterpret_cast<const float4*>(&Ks[(kg * 4 + j) * AS_F32 + d]);",
                    "kv[j] = musa_ld_h4_f4(&Ks[(kg * 4 + j) * AS_F32 + d]);",
                    1,
                )
                .replace(
                    "const float4 va = *reinterpret_cast<const float4*>(&Ks[t * AS_F32 + dg_pv * 8]);\n"
                    "                const float4 vb = *reinterpret_cast<const float4*>(&Ks[t * AS_F32 + dg_pv * 8 + 4]);",
                    "const float4 va = musa_ld_h4_f4(&Ks[t * AS_F32 + dg_pv * 8]);\n"
                    "                const float4 vb = musa_ld_h4_f4(&Ks[t * AS_F32 + dg_pv * 8 + 4]);",
                    1,
                )
                .replace(
                    "    __shared__ float sv[256][kTopK + 1];\n"
                    "    __shared__ int si[256][kTopK + 1];\n",
                    "",
                    1,
                )
                .replace(
                    "#pragma unroll\n"
                    "    for (int j = 0; j < kTopK; ++j) {\n"
                    "        sv[tid][j] = lv[j];\n"
                    "        si[tid][j] = li[j];\n"
                    "    }\n",
                    "",
                    1,
                )
                .replace(
                    "        float v = head < kTopK ? sv[tid][head] : -INFINITY;\n"
                    "        int id = head < kTopK ? si[tid][head] : 0x7fffffff;",
                    "        float v = -INFINITY;\n"
                    "        int id = 0x7fffffff;\n"
                    "#pragma unroll\n"
                    "        for (int j = 0; j < kTopK; ++j) {\n"
                    "            if (j == head) { v = lv[j]; id = li[j]; }\n"
                    "        }",
                    1,
                )
            )
        elif p.name == "qsa_select.cu":
            rewritten = (
                rewritten.replace("constexpr int S2_KC = 32;", "constexpr int S2_KC = 16;", 1)
                .replace("constexpr int TK_T = 1024;", "constexpr int TK_T = 512;", 1)
                .replace("constexpr int TS_STRIDE = 32, TS_CAP = 4096;", "constexpr int TS_STRIDE = 32, TS_CAP = 2048;", 1)
            )
        if rewritten == text:
            return cu_path_str
        tmp_dir = Path("/tmp/herd_musa_src")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha1(f"{os.getpid()}:{p}".encode()).hexdigest()[:12]
        tmp_file = tmp_dir / f"{p.stem}_{digest}.cu"
        tmp_file.write_text(f'#line 1 "{p}"\n{rewritten}', encoding="utf-8", errors="surrogateescape")
        temp_rewrites.append((tmp_file, p))
        parent_str = str(p.parent)
        if parent_str not in extra_include_dirs:
            extra_include_dirs.append(parent_str)
        return str(tmp_file)

    cu_extra_defs: list[str] = []
    disable_mtgpu_cse = True
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg.endswith((".cu", ".hip")) and os.path.exists(arg):
            bname = os.path.basename(arg)
            if bname == "iq_kernels.cu":
                # iq_kernels.cu has no repeated null-checked pointer dereference;
                # disabling MTGPU CSE stalls clang-14 regalloc for >13 min on its
                # 9000-line unrolled LUT templates.
                disable_mtgpu_cse = False
            if not is_cmake_id_probe:
                cu_extra_defs.append("-D__CUDA_ARCH__=610")
                if bname == "fattn.cu":
                    cu_extra_defs.append("-DGGML_USE_HIP=1")
                elif bname == "qsa_prompt_attn.cu":
                    cu_extra_defs.append("-DSTRATA_HIP_GFX906=1")
        if arg in ("-dlink", "--device-link"):
            has_dlink = True
            i += 1
            continue
        if arg in ("-c",):
            has_compile_only = True
            out_args.append(arg)
            i += 1
            continue
        if arg in ("-E", "-M", "-MM"):
            has_preprocess = True
            out_args.append(arg)
            i += 1
            continue
        if arg == "-o" and i + 1 < len(argv):
            out_file = argv[i + 1]
            out_args.extend([arg, out_file])
            i += 2
            continue
        if arg == "-MF" and i + 1 < len(argv):
            dep_file = argv[i + 1]
            out_args.extend([arg, dep_file])
            i += 2
            continue
        if arg == "-x" and i + 1 < len(argv):
            lang = argv[i + 1]
            if lang == "cu":
                out_args.extend(["-x", "musa"])
            else:
                out_args.extend(["-x", lang])
            i += 2
            continue
        if arg in skip_next_flags:
            i += 2
            continue
        if arg.startswith(drop_prefix_flags) or arg in drop_exact_flags or arg in drop_libs:
            i += 1
            continue
        if arg.startswith("-Xcompiler=") or arg == "-Xcompiler":
            raw = arg.split("=", 1)[1] if "=" in arg else (argv[i + 1] if i + 1 < len(argv) else "")
            if "=" not in arg:
                i += 1
            for sub in raw.split(","):
                if not sub:
                    continue
                if sub in ("-fno-inline", "-fpatchable-function-entry=16", "-fcf-protection=none"):
                    out_args.extend(["-Xarch_host", sub])
                elif sub.startswith("-fno-ipa-"):
                    continue
                else:
                    out_args.append(sub)
            i += 1
            continue
        if arg.startswith("-Xlinker="):
            raw = arg.split("=", 1)[1]
            for sub in raw.split(","):
                if sub:
                    out_args.append(f"-Wl,{sub}")
            i += 1
            continue
        if arg == "-Xlinker" and i + 1 < len(argv):
            out_args.append(f"-Wl,{argv[i + 1]}")
            i += 2
            continue
        if arg.endswith((".cu", ".hip")) and os.path.exists(arg):
            src_arg = arg if is_cmake_id_probe else maybe_rewrite_cu(arg)
            out_args.extend(["-x", "c++" if is_cmake_id_probe else "musa", src_arg])
            i += 1
            continue
        out_args.append(arg)
        i += 1

    env = ensure_runtime_env()
    if has_dlink and out_file:
        # MUSA mcc compiles non-RDC natively; emit an empty relocatable object for CMake dlink steps.
        res = subprocess.run(
            ["gcc", "-x", "c", "-c", "/dev/null", "-o", out_file],
            env=env,
        )
        return res.returncode

    if is_cmake_id_probe:
        emit_nvcc_probe_lines(is_compile_probe=True)
        cmd = [
            "/usr/bin/g++",
            "-D__CUDACC__=1",
            "-D__NVCC__=1",
            "-D__CUDACC_VER_MAJOR__=12",
            "-D__CUDACC_VER_MINOR__=0",
            "-D__CUDACC_VER_BUILD__=140",
            *out_args,
            f"-L{MUSA_HOME / 'lib'}",
            "-lmusart", "-lmusa", "-lmublas", "-ldl",
        ]
        res = subprocess.run(cmd, env=env)
        return res.returncode

    cmd = [
        MCC,
        "--offload-arch=mp_21",
        "-D__MUSA_BUILD__=1",
        "-Dconsteval=constexpr",
        # Work around MUSA 4.3.0 MTGPU CSE hoisting guarded loads across repeated
        # null-checked pointer branches (e.g. `(at ? *at : pos)` -> illegal address 700).
        *(["-mllvm", "--mtgpu-enable-cse=false"] if disable_mtgpu_cse else []),
        *cu_extra_defs,
        "-isystem", str(COMPAT_INC),
        "-isystem", str(MUSA_HOME / "include"),
        "-include", str(COMPAT_INC / "herd_musa_postwrap.h"),
        *(sum((["-I", d] for d in extra_include_dirs), [])),
        *out_args,
    ]
    if not has_compile_only and not has_preprocess:
        cmd.extend([f"-L{MUSA_HOME / 'lib'}", "-L/usr/lib/musa", "-lmusart", "-lmusa", "-lmublas", "-ldl"])

    if has_verbose_probe:
        emit_nvcc_probe_lines(is_compile_probe=True)
    try:
        res = subprocess.run(cmd, env=env)
        if res.returncode == 0 and dep_file and temp_rewrites and os.path.exists(dep_file):
            try:
                dp = Path(dep_file)
                dtext = dp.read_text(encoding="utf-8", errors="surrogateescape")
                for tf, orig_p in temp_rewrites:
                    dtext = dtext.replace(str(tf), str(orig_p))
                dp.write_text(dtext, encoding="utf-8", errors="surrogateescape")
            except OSError:
                pass
        return res.returncode
    finally:
        for tf, _ in temp_rewrites:
            try:
                tf.unlink(missing_ok=True)
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
