import pathlib, re
_SRC = pathlib.Path(__file__).resolve().parent.parent / "src"
_RE = re.compile(r"(?m)^#include \"(seams_[a-z0-9_]+\.inl)\"[ \t]*\r?\n?")
def load_grouped_moe_seams_sources(path=None):
    p = (_SRC / "seams.cpp") if path is None else pathlib.Path(path)
    return _RE.sub(lambda m: (p.parent / m.group(1)).read_text(encoding="utf-8"), p.read_text(encoding="utf-8"))
