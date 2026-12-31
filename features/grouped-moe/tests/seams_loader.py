import pathlib, re
_SRC = pathlib.Path(__file__).resolve().parent.parent / "src"
_INC_RE = re.compile(r"(?m)^#include \"((?!saw4_prefill_gemm\.cuh)(?:seams|imma|gdn_leap|attention_overhaul|saw4|hachi|seams_cuda)_[a-z0-9_]+\.(?:cuh|inl))\"[ \t]*\r?\n?")
def expand_local_includes(path):
    p = pathlib.Path(path)
    return _INC_RE.sub(lambda m: (p.parent / m.group(1)).read_text(encoding="utf-8"), p.read_text(encoding="utf-8"))
def load_grouped_moe_seams_sources(path=None):
    return expand_local_includes((_SRC / "seams.cpp") if path is None else path)
def load_grouped_moe_hip_sources(name):
    return expand_local_includes(_SRC / name)
