"""Shared loader for grouped-moe, leapquant-v3, and turboquant-kv same-TU .inl/.cuh splits."""
import pathlib
import re

_SRC = pathlib.Path(__file__).resolve().parent.parent / "src"
_INC_RE = re.compile(
    r'(?m)^#include "(?!saw4_prefill_gemm\.cuh")'
    r'((?:seams|imma|gdn_leap|attention_overhaul|saw4|hachi|seams_cuda|grouped_hip|musa_sym_tp3|musa_sym_pp|qsa_fp16_musa|imma_gr_u4_asym|musa_sym_tp2)_[a-z0-9_]+\.(?:cuh|inl))"[ \t]*\r?\n?'
)


def expand_local_includes(path):
    p = pathlib.Path(path)
    text = p.read_text(encoding="utf-8")
    for _ in range(8):
        nxt, n = _INC_RE.subn(lambda m: (p.parent / m.group(1)).read_text(encoding="utf-8"), text)
        if n == 0:
            break
        text = nxt
    return text


def load_grouped_moe_seams_sources(path=None):
    return expand_local_includes((_SRC / "seams.cpp") if path is None else path)


def load_grouped_moe_hip_sources(name):
    return expand_local_includes(_SRC / name)
