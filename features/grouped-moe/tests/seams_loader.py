import pathlib, re
_SRC = pathlib.Path(__file__).resolve().parent.parent / "src"
_SEAMS_RE = re.compile(r"(?m)^#include \"(seams_[a-z0-9_]+\.inl)\"[ \t]*\r?\n?")
_CUH_RE = re.compile(r"(?m)^#include \"(imma_[a-z0-9_]+\.cuh)\"[ \t]*\r?\n?")
def expand_local_includes(path):
    p = pathlib.Path(path)
    t = p.read_text(encoding="utf-8")
    t = _SEAMS_RE.sub(lambda m: (p.parent / m.group(1)).read_text(encoding="utf-8"), t)
    return _CUH_RE.sub(lambda m: (p.parent / m.group(1)).read_text(encoding="utf-8"), t)
def load_grouped_moe_seams_sources(path=None):
    return expand_local_includes((_SRC / "seams.cpp") if path is None else path)
def load_grouped_moe_hip_sources(name):
    return expand_local_includes(_SRC / name)
