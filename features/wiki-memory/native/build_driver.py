"""Build the opt-in driver beside, never in or over, an existing Ninja build."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess

from prepare_driver import prepare


def unique(items, label):
    values = list(items)
    if len(values) != 1:
        raise ValueError(f"expected exactly one {label}, found {len(values)}")
    return values[0]


def output(argv):
    return argv[argv.index("-o") + 1] if "-o" in argv else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    build = args.build.resolve(strict=True)
    out = args.out.resolve()
    repo = Path(__file__).resolve().parent
    records = json.loads((build / "compile_commands.json").read_text())
    record = unique((r for r in records if r["file"].endswith("/src/poly/main.cpp")
                     and "strata-poly.dir" in r.get("command", r.get("output", ""))), "strata-poly compile command")
    source = Path(record["file"]).resolve(strict=True)
    upstream = source.parents[2]
    if out == build or build in out.parents or upstream in out.parents or out == upstream:
        raise ValueError("use a new output directory outside both upstream and the original build")
    obj = out / "main.cpp.o"
    copied = out / "main.cpp"
    executable = out / "strata-poly"
    parts = record.get("arguments") or shlex.split(record["command"])
    obj_orig = Path(record["directory"], output(parts)).resolve()
    src_idx = unique((i for i, t in enumerate(parts) if t == record["file"]), "compile source")
    parts[src_idx] = str(copied)
    parts[parts.index("-o") + 1] = str(obj)
    parts.extend(("-I", str(source.parent), "-I", str(repo)))
    raw = subprocess.check_output(["ninja", "-t", "commands", "strata-poly"], cwd=build, text=True)
    link = unique((p for line in raw.splitlines() if (p := shlex.split(line)) and output(p)
                   and Path(output(p)).name == "strata-poly"), "strata-poly linker command")
    if link[:2] == [":", "&&"]:
        link = link[2:]
    if link[-2:] == ["&&", ":"]:
        link = link[:-2]
    if set(link) & {"&&", "||", ";", "|", "<", ">"}:
        raise ValueError("unrecognized shell wrapping in native link recipe")
    obj_idx = unique((i for i, t in enumerate(link) if t.endswith(".o")
                      and Path(build, t).resolve() == obj_orig), "original main object")
    link[obj_idx] = str(obj)
    link[link.index("-o") + 1] = str(executable)
    driver = prepare(source.read_bytes())
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    copied.write_text(driver)
    subprocess.run(parts, cwd=record["directory"], check=True)
    subprocess.run(link, cwd=build, check=True)
    print(executable)


if __name__ == "__main__":
    main()
