#!/usr/bin/env python3
"""Structural and static contract verifier for atomic-engine-herd.

Zero dependencies. Exit 0 only when every check passes.

The host used to develop the modular cutover has no cmake and no C++ compiler.
This script is the local proof that the repository still obeys the shape the
C++ tests assume: build files balance, modules agree with their runtime
descriptors, the dependency graph is acyclic, the disabled patches are gone,
Chesterton's linker-section fences survived, and the fail-closed strings are
still present verbatim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import sys
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

CHECK_NAMES = [
    "cmake_balance",
    "cmake_file_refs",
    "no_legacy_patches_refs",
    "single_constructor_invariant",
    "elf_section_fence",
    "manifest_and_dag_sync",
    "default_enabled_sync",
    "cet_flag_discipline",
    "no_autoload_single_owner",
    "dependency_direction",
    "cxx_includes_and_balance",
    "cxx_werror_and_hygiene",
    "attach_target_type_discipline",
    "elf_retain_and_failclosed_fence",
    "selector_spec_model",
    "config_export_gate_parity",
    "standalone_modules_upstream_paths",
    "cpp_diamond_fixture_parity",
    "batch_copy_draft_abi_pin",
    "grouped_moe_abi_pin",
    "build_backend_contract",
]

CMAKE_BLOCKS = {
    "if": "endif",
    "foreach": "endforeach",
    "function": "endfunction",
    "macro": "endmacro",
    "while": "endwhile",
}

CMAKE_KEYWORDS = {
    "OPTION", "DEFAULT", "SUMMARY", "DEPENDS", "OBJECTS", "API_SOURCES", "HIP_SOURCES", "CUDA_SOURCES",
    "PUBLIC_INCLUDE_DIRS", "PRIVATE_INCLUDE_DIRS", "LINK_PUBLIC", "LINK_PRIVATE",
    "API_LINK_PUBLIC", "API_LINK_PRIVATE", "COMPILE_DEFINITIONS", "HOOK_UPSTREAM_TUS",
}

CMAKE_VALUE_KEYWORDS = {"OPTION", "DEFAULT", "SUMMARY"}

# Generated build trees. This checkout keeps several side-by-side configure
# directories (build-cap, build-graph, build-ring, ...), and their generated
# CMakeFiles/*.cmake reference files that only exist inside that tree. Those are
# build artifacts, not repository sources, so every walk skips them.
SKIP_DIRS = {".git", "third_party", "build"}


def skipped_dir(name: str) -> bool:
    return name in SKIP_DIRS or name.startswith("build-")


LEGACY_DOC_ALLOWLIST = {
    ".agent/skills/feature-modules/SKILL.md",
}

UPSTREAM_LOCAL_HEADERS = re.compile(r"^(?:llama|ggml|dobby|hip|roc)")
SOURCE_SUFFIXES = {".cpp", ".cc", ".cxx", ".c", ".hpp", ".hxx", ".h"}


@dataclass
class Result:
    name: str
    ok: bool
    details: list[str] = field(default_factory=list)

    def add(self, ok: bool, message: str) -> None:
        if not ok:
            self.ok = False
            self.details.append(message)


class Report:
    def __init__(self) -> None:
        self.results: dict[str, Result] = {name: Result(name, True) for name in CHECK_NAMES}

    def result(self, name: str) -> Result:
        return self.results[name]

    def emit(self) -> int:
        failed = 0
        for name in CHECK_NAMES:
            r = self.results[name]
            status = "PASS" if r.ok else "FAIL"
            print(f"[{status}] {name}")
            for line in r.details:
                print(f"    {line}")
            if not r.ok:
                failed += 1
        print(f"\n{len(CHECK_NAMES) - failed}/{len(CHECK_NAMES)} checks passed")
        return 0 if failed == 0 else 1


def rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def walk_files(root: Path, suffixes: set[str] | None = None) -> Iterable[Path]:
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if not skipped_dir(d)]
        for name in files:
            p = Path(base) / name
            if suffixes is not None and p.suffix.lower() not in suffixes:
                continue
            yield p


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def strip_cmake_comments(text: str) -> str:
    out: list[str] = []
    in_string = False
    escaped = False
    i = 0
    while i < len(text):
        c = text[i]
        if in_string:
            out.append(c)
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                in_string = False
            i += 1
            continue
        if c == '"':
            in_string = True
            out.append(c)
            i += 1
            continue
        if c == "#":
            while i < len(text) and text[i] != "\n":
                i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def sanitize_cpp(text: str, *, blank_strings: bool = True) -> str:
    """Strip comments and optionally blank strings/chars, preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if c == "/" and nxt == "*":
            i += 2
            while i < n:
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    i += 2
                    break
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        if blank_strings and c in {'"', "'"}:
            quote = c
            out.append(quote)
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == quote:
                    out.append(quote)
                    i += 1
                    break
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def extract_call_blocks(text: str, name: str) -> list[str]:
    blocks: list[str] = []
    for match in re.finditer(r"(?<![\w:])" + re.escape(name) + r"\s*\(", text):
        start = match.end() - 1
        depth = 0
        in_string = False
        escaped = False
        for i in range(start, len(text)):
            c = text[i]
            if in_string:
                if escaped:
                    escaped = False
                elif c == "\\":
                    escaped = True
                elif c == '"':
                    in_string = False
                continue
            if c == '"':
                in_string = True
            elif c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    blocks.append(text[start + 1:i])
                    break
    return blocks


def command_spans(text: str) -> list[tuple[str, int, int]]:
    """Return (name, start, end) spans for `name(...)` calls on their own line."""
    spans: list[tuple[str, int, int]] = []
    for match in re.finditer(r"(?m)^[ \t]*([A-Za-z_][A-Za-z0-9_]*)\s*\(", text):
        name = match.group(1)
        start = match.end() - 1
        depth = 0
        in_string = False
        escaped = False
        for i in range(start, len(text)):
            c = text[i]
            if in_string:
                if escaped:
                    escaped = False
                elif c == "\\":
                    escaped = True
                elif c == '"':
                    in_string = False
                continue
            if c == '"':
                in_string = True
            elif c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    spans.append((name, match.start(), i + 1))
                    break
    return spans


def blank_command_bodies(text: str, names: set[str]) -> str:
    """Blank the given commands wholesale, preserving line numbers.

    message(...) bodies are prose. features/dflash2/CMakeLists.txt names
    spec/suffix_drafter.cpp while explaining a seam, and a prose sentence is not
    a file reference.
    """
    out = text
    for name, start, end in reversed(command_spans(text)):
        if name.lower() not in names:
            continue
        out = out[:start] + "\n" * out[start:end].count("\n") + out[end:]
    return out


def split_top_level(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    in_string = False
    escaped = False
    current: list[str] = []
    for c in text:
        if in_string:
            current.append(c)
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                in_string = False
            continue
        if c == '"':
            in_string = True
            current.append(c)
        elif c in "([{":
            depth += 1
            current.append(c)
        elif c in ")]}":
            depth -= 1
            current.append(c)
        elif c == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(c)
    if current:
        parts.append("".join(current).strip())
    return parts


def unquote(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        return text[1:-1]
    return text


def strip_string_literals(text: str) -> str:
    return re.sub(r'"(?:\\.|[^"\\])*"', '""', text)


@dataclass
class FeatureDecl:
    name: str
    depends: list[str]
    default: bool
    summary: str
    path: Path
    objects: list[str] = field(default_factory=list)
    private_image: bool = False


@dataclass
class ModuleDecl:
    name: str
    requires: list[str]
    default: bool
    path: Path


def parse_feature_decls(root: Path, report: Report) -> dict[str, FeatureDecl]:
    decls: dict[str, FeatureDecl] = {}
    # Feature directories nest: features/kv-runtime/p1-trace declares
    # kv-p1-trace, and features/dflash2/{startup,taps} own descriptors. A
    # single-level glob missed both and reported their modules as undeclared.
    for cmake_file in sorted((root / "features").rglob("CMakeLists.txt")):
        text = strip_cmake_comments(read_text(cmake_file))
        for block in extract_call_blocks(text, "herd_declare_feature"):
            try:
                tokens = shlex.split(block, comments=False, posix=True)
            except ValueError as exc:
                report.result("manifest_and_dag_sync").add(False, f"{rel(cmake_file, root)}: bad tokens: {exc}")
                continue
            if not tokens:
                continue
            name = tokens[0]
            values: dict[str, list[str]] = defaultdict(list)
            current: str | None = None
            for tok in tokens[1:]:
                upper = tok.upper()
                if upper in CMAKE_KEYWORDS:
                    current = upper
                elif current:
                    values[current].append(tok)
            default = (values.get("DEFAULT", ["OFF"])[0] == "ON")
            # PRIVATE_IMAGE is a one-value keyword, so it lands under no current
            # keyword unless it opens the call: detect it before the token walk.
            private_image = re.search(r"\bPRIVATE_IMAGE\b", block) is not None
            decls[name] = FeatureDecl(
                name=name,
                depends=values.get("DEPENDS", []),
                default=default,
                summary=" ".join(values.get("SUMMARY", [])),
                path=cmake_file,
                objects=values.get("OBJECTS", []),
                private_image=private_image,
            )
    return decls


def extract_requires_from_cpp(cpp_text: str, arg: str) -> list[str]:
    arg = arg.strip()
    if arg in {"nullptr", "NULL", "0", ""}:
        return []
    base = arg.replace("[]", "").strip()
    patterns = [
        rf"\b{re.escape(base)}\s*\[\s*\]\s*=\s*\{{(.*?)\}};",
        rf"\b{re.escape(base)}\s*=\s*\{{(.*?)\}};",
    ]
    for pattern in patterns:
        m = re.search(pattern, cpp_text, re.S)
        if m:
            body = m.group(1)
            return re.findall(r'"([^"]+)"', body)
    return []


def resolve_string_token(cpp_text: str, token: str) -> str:
    """Resolve a descriptor name that may be a literal or a named constant.

    features/kv-runtime/p1-trace declares `constexpr char module[] =
    "kv-p1-trace";` and passes `module` to HERD_MODULE. Reading the argument as
    a raw identifier made that module look undeclared, so the constant's
    initializer is followed. An unresolvable token is returned unchanged: the
    manifest check then reports the real disagreement instead of hiding it.
    """
    token = token.strip()
    quoted = re.fullmatch(r"\"((?:\\.|[^\"\\])*)\"", token)
    if quoted:
        return quoted.group(1)
    if not re.fullmatch(r"[A-Za-z_]\w*", token):
        return token
    match = re.search(
        r"\b(?:constexpr|const)\s+(?:[A-Za-z_]\w*(?:::\w+)*\s+)*\**\s*"
        + re.escape(token)
        + r"\s*(?:\[\s*\])?\s*=\s*\"((?:\\.|[^\"\\])*)\"",
        cpp_text,
    )
    return match.group(1) if match else token


def parse_module_decls(root: Path) -> dict[str, ModuleDecl]:
    decls: dict[str, ModuleDecl] = {}
    # Descriptors are compiled source, not test fixtures: they live under
    # features/<feature>/**/src/*.cpp (dflash2's in startup/src and taps/src)
    # or directly in the feature directory (kv-runtime/p1-trace/trace.cpp).
    # Test files define throwaway probe descriptors, so they are excluded.
    for cpp in sorted((root / "features").rglob("*.cpp")):
        if "tests" in cpp.relative_to(root / "features").parts or cpp.parent == root / "features/core/probes":
            continue
        # Descriptor names are string literals: keep them. Comments are removed,
        # but blanking strings would parse every name as the empty string.
        text = sanitize_cpp(read_text(cpp), blank_strings=False)
        for block in extract_call_blocks(text, "HERD_MODULE"):
            parts = split_top_level(block)
            if len(parts) < 5:
                continue
            name = resolve_string_token(text, parts[1])
            requires = extract_requires_from_cpp(text, parts[3])
            default = parts[4].strip() == "true"
            decls[name] = ModuleDecl(name=name, requires=requires, default=default, path=cpp)
    return decls


def topo_sort(graph: dict[str, list[str]]) -> tuple[list[str], str | None]:
    # Count dependencies still unresolved for each node. Dependencies must be
    # emitted before dependents; indegree[dependent] is its number of deps.
    remaining = {name: len([d for d in deps if d in graph]) for name, deps in graph.items()}
    children: dict[str, list[str]] = defaultdict(list)
    for name, deps in graph.items():
        for dep in deps:
            if dep in graph:
                children[dep].append(name)
    queue = deque([name for name in graph if remaining[name] == 0])
    order: list[str] = []
    while queue:
        node = queue.popleft()
        order.append(node)
        for child in children.get(node, []):
            remaining[child] -= 1
            if remaining[child] == 0:
                queue.append(child)
    if len(order) != len(graph):
        cyc = sorted(name for name, n in remaining.items() if n > 0)
        return order, "cycle among: " + ", ".join(cyc)
    return order, None


def check_cmake_balance(root: Path, report: Report) -> None:
    r = report.result("cmake_balance")
    try:
        compile(Path(__file__).resolve().read_text(encoding="utf-8"), str(Path(__file__).resolve()), "exec")
    except Exception as exc:
        r.add(False, f"tools/verify_modules.py does not compile: {exc}")
    cmake_files = sorted(
        {p for p in walk_files(root) if p.name in {"CMakeLists.txt"} or p.suffix == ".cmake"}
        - {p for p in walk_files(root) if "third_party" in p.parts}
    )
    if not cmake_files:
        r.add(False, "no CMake files found")
        return

    # A name used in mutually exclusive branches of one if/else is not a real
    # duplicate. Two registrations that can both be configured are.
    ctest_sites: dict[str, list[tuple[str, tuple]]] = defaultdict(list)

    def path_exclusive(a: tuple, b: tuple) -> bool:
        limit = min(len(a), len(b))
        for i in range(limit):
            if a[i][0] == b[i][0] and a[i][1] != b[i][1]:
                return a[:i] == b[:i]
        return False

    for path in cmake_files:
        text = strip_cmake_comments(read_text(path))
        stack: list[list] = []
        if_serial = 0
        for lineno, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if re.match(r"^if\s*\(", stripped, re.I):
                if_serial += 1
                stack.append([if_serial, 0])
            elif re.match(r"^else(if)?\s*(\(|$)", stripped, re.I) and stack:
                stack[-1][1] += 1
            elif re.match(r"^endif\s*(\(|$)", stripped, re.I) and stack:
                stack.pop()
            for m in re.finditer(r"\badd_test\s*\(\s*NAME\s+([A-Za-z0-9_.+\-]+)", line):
                path_key = tuple((item[0], item[1]) for item in stack)
                ctest_sites[m.group(1)].append((f"{rel(path, root)}:{lineno}", path_key))
    for name, sites in sorted(ctest_sites.items()):
        for i, (loc_a, path_a) in enumerate(sites):
            for loc_b, path_b in sites[i + 1:]:
                if not path_exclusive(path_a, path_b):
                    r.add(False, f"duplicate add_test(NAME {name}) at {loc_a}, {loc_b}")

    for path in cmake_files:
        raw = read_text(path)
        text = strip_cmake_comments(raw)
        paren = 0
        in_string = False
        escaped = False
        for ch in text:
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "(":
                paren += 1
            elif ch == ")":
                paren -= 1
                if paren < 0:
                    r.add(False, f"{rel(path, root)}: extra ')'")
                    break
        if paren != 0:
            r.add(False, f"{rel(path, root)}: unbalanced parentheses ({paren})")
        stack: list[tuple[str, int]] = []
        for lineno, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            for opener, closer in CMAKE_BLOCKS.items():
                if re.match(rf"^{opener}\b", stripped, re.I):
                    stack.append((closer, lineno))
                    break
                if re.match(rf"^{closer}\b", stripped, re.I):
                    if not stack:
                        r.add(False, f"{rel(path, root)}:{lineno}: unexpected {closer}")
                    else:
                        want, start_line = stack.pop()
                        if want != closer:
                            r.add(False, f"{rel(path, root)}:{lineno}: {closer} closes {want} opened at {start_line}")
        for closer, start_line in stack:
            r.add(False, f"{rel(path, root)}:{start_line}: missing {closer}")


def check_cmake_file_refs(root: Path, report: Report) -> None:
    r = report.result("cmake_file_refs")
    cmake_files = sorted(
        {p for p in walk_files(root) if p.name == "CMakeLists.txt" or p.suffix == ".cmake"}
        - {p for p in walk_files(root) if "third_party" in p.parts}
    )
    # A reference starts at a token boundary: not inside a ${...} expansion
    # (whose value may end in a path separator) and not in the tail of one.
    file_re = re.compile(
        r"(?<![A-Za-z0-9_$/.+@{}-])[A-Za-z0-9_./+@-]+\.(?:cmake\.in|cmake|cpp|cc|cxx|c|hpp|hxx|h)(?![A-Za-z0-9_])"
    )

    def collect_hook_tus(text: str) -> set[str]:
        hook_tokens: set[str] = set()
        for block in extract_call_blocks(text, "herd_declare_feature"):
            try:
                tokens = shlex.split(block, comments=False, posix=True)
            except ValueError:
                continue
            current: str | None = None
            for tok in tokens[1:]:
                upper = tok.upper()
                if upper in CMAKE_KEYWORDS:
                    current = upper
                elif current == "HOOK_UPSTREAM_TUS":
                    hook_tokens.add(tok)
        return hook_tokens

    def collect_pattern_tokens(text: str) -> set[str]:
        pattern_tokens: set[str] = set()
        for m in re.finditer(r'\bPATTERN\s+"([^"]+)"', text):
            pattern_tokens.add(m.group(1))
        for m in re.finditer(r"\bPATTERN\s+([^\s\)\"]+)", text):
            pattern_tokens.add(m.group(1))
        return pattern_tokens

    for path in cmake_files:
        text = strip_cmake_comments(read_text(path))
        hook_tokens = collect_hook_tus(text)
        pattern_tokens = collect_pattern_tokens(text)
        # Prose and match patterns are not paths: drop message() bodies and the
        # right-hand side of MATCHES before looking for file references.
        scannable = re.sub(r'\bMATCHES\s+"(?:\\.|[^"\\])*"', "MATCHES", blank_command_bodies(text, {"message"}))
        # These CMake directory variables have known roots. Expose their literal
        # suffixes to the same existence check as ordinary source references.
        scannable = re.sub(
            r"\$\{CMAKE_(?:CURRENT_SOURCE_DIR|CURRENT_LIST_DIR|SOURCE_DIR)\}/",
            "",
            scannable,
        )
        # A call that builds its arguments from a variable prefix, e.g.
        # herd_add_private_cpu_check(... "$<source>") with
        # add_executable("../../features/${source}"), is resolved against that
        # literal prefix; the token alone is relative to features/.
        prefixes = sorted(
            {m.group(1) for m in re.finditer(r'"([^"$]*)\$\{', text) if m.group(1)}
        )
        refs: list[str] = []
        for m in re.finditer(r"\badd_subdirectory\s*\(\s*([^\s\)]+)", text):
            refs.append(m.group(1).strip().strip('"'))
        refs.extend(m.group(0) for m in file_re.finditer(scannable))
        for token in refs:
            if token in hook_tokens or token in pattern_tokens:
                continue
            if token.startswith(("${", "$<", "/", "HTTP", "http", "-", "+")):
                continue
            if "third_party/upstream" in token or token.endswith("Targets.cmake"):
                continue
            if Path(token).name.startswith(("ggml-", "llama-", "dobby")):
                continue
            candidates = [path.parent / token, root / token, root / "third_party/upstream/engine" / token]
            candidates.extend(path.parent / prefix / token for prefix in prefixes)
            if not any(c.exists() for c in candidates):
                r.add(False, f"{rel(path, root)}: missing referenced path {token}")
    if not cmake_files:
        r.add(False, "no CMake files found")


def check_no_legacy_patches(root: Path, report: Report, allow_legacy: bool) -> None:
    r = report.result("no_legacy_patches_refs")
    patches = root / "patches"
    if patches.exists() and not allow_legacy:
        r.add(False, "patches/ still exists; rerun with --allow-legacy-patches during transition")
    # The verifier's own text contains the banned literal, so the copy that
    # belongs to the root being checked is exempt. Comparing against
    # __file__ instead would flag the target root's own script whenever
    # --root points at an independent checkout.
    script_path = (root / "tools/verify_modules.py").resolve()
    for path in walk_files(root):
        rp = rel(path, root)
        if path.resolve() == script_path or rp in LEGACY_DOC_ALLOWLIST:
            continue
        if path.suffix.lower() not in {".cpp", ".hpp", ".h", ".c", ".cmake", ".in", ".txt", ".md", ".sh", ".py"}:
            continue
        raw = read_text(path)
        if allow_legacy and rp.startswith("patches/"):
            continue
        if path.suffix.lower() in SOURCE_SUFFIXES:
            checked = sanitize_cpp(raw)
        elif path.suffix == ".cmake" or path.name == "CMakeLists.txt":
            checked = strip_cmake_comments(raw)
        else:
            checked = raw
        if re.search(r"patches/herd_", checked):
            r.add(False, f"{rp}: references patches/herd_*")
        if (path.suffix == ".cmake" or path.name == "CMakeLists.txt") and re.search(r"(?<![A-Za-z0-9_])herd_seams(?![A-Za-z0-9_])", checked):
                r.add(False, f"{rp}: references bare CMake target herd_seams")


def check_single_constructor(root: Path, report: Report) -> None:
    r = report.result("single_constructor_invariant")
    feature_root = root / "features"
    if not feature_root.exists():
        r.add(False, "features/ does not exist")
        return
    one_hundred_two: list[Path] = []
    for path in walk_files(feature_root, SOURCE_SUFFIXES):
        text = sanitize_cpp(read_text(path))
        if re.search(r"__attribute__\s*\(\(\s*constructor\s*\(\s*102\s*\)\s*\)\s*\)", text):
            one_hundred_two.append(path)
        if "constructor" in text and re.search(r"constructor\s*\(\s*101\s*\)", text):
            r.add(False, f"{rel(path, root)}: constructor(101) remains")
        if "/core/" not in str(path) and re.search(r"\bHERD_SEAM\s*\(", text):
            r.add(False, f"{rel(path, root)}: bare HERD_SEAM in a non-core feature")
    expected = feature_root / "core" / "src" / "herd_patch.cpp"
    if len(one_hundred_two) != 1:
        r.add(False, f"expected exactly one constructor(102), found {len(one_hundred_two)}: "
                     + ", ".join(rel(p, root) for p in one_hundred_two))
    elif one_hundred_two[0].resolve() != expected.resolve():
        r.add(False, f"constructor(102) is in {rel(one_hundred_two[0], root)}, expected core/src/herd_patch.cpp")


def anchor_declaration(source: str, anchor: str) -> str | None:
    match = re.search(r"\b" + re.escape(anchor) + r"\b", source)
    if match is None:
        return None
    start = max(source.rfind("__attribute__", 0, match.start()),
                source.rfind("extern", 0, match.start()))
    if start < 0:
        start = match.start()
    end = source.find(";", match.end())
    if end < 0:
        end = min(len(source), match.end() + 512)
    return source[start:end + 1]


def check_elf_fences(root: Path, report: Report) -> None:
    r = report.result("elf_section_fence")
    core_sources = [
        root / "features/core/include/herd/module.hpp",
        root / "features/core/include/herd/patch.hpp",
        root / "features/core/src/herd_patch.cpp",
    ]
    joined = "\n".join(read_text(p) for p in core_sources if p.exists())
    for token in ["HERD_MODULE", "HERD_SEAM", "HERD_MODULE_SEAM"]:
        if not re.search(r"#define\s+" + token + r"\s*\(", joined):
            r.add(False, f"macro {token} is missing")
    fences = {
        "HERD_MODULE macro": r"#define\s+HERD_MODULE\b[\s\S]*?herd_module_##tag\[1\][\s\S]*?aligned\(8\)[\s\S]*?section\(HERD_MODULE_SECTION\)",
        "HERD_SEAM macro": r"#define\s+HERD_SEAM\b[\s\S]*?HERD_CAT\(herd_seam_, tag\)\[1\][\s\S]*?aligned\(8\)[\s\S]*?section\(HERD_SEAM_SECTION\)",
        "HERD_MODULE_SEAM macro": r"#define\s+HERD_MODULE_SEAM\b[\s\S]*?HERD_CAT\(herd_seam_, tag\)\[1\][\s\S]*?aligned\(8\)[\s\S]*?section\(HERD_SEAM_SECTION\)",
    }
    for label, pattern in fences.items():
        if not re.search(pattern, joined, re.S):
            r.add(False, f"{label} lost [1] + aligned(8) + section fence")

    for anchor, section_macro in [
        ("herd_seam_section_anchor", "HERD_SEAM_SECTION"),
        ("herd_module_section_anchor", "HERD_MODULE_SECTION"),
    ]:
        declaration = anchor_declaration(joined, anchor)
        if declaration is None:
            r.add(False, f"anchor {anchor} is missing")
            continue
        normalized = re.sub(r"\s+", "", declaration)
        required = [f"{anchor}[1]", "aligned(8)", f"section({section_macro})"]
        missing = [token for token in required if token not in normalized]
        if missing:
            r.add(False, f"{anchor} declaration lost: {', '.join(missing)}")


def feature_module_binding(
    features: dict[str, FeatureDecl],
    modules: dict[str, ModuleDecl],
) -> dict[str, ModuleDecl]:
    """Map each declared feature to the descriptor that owns it.

    An ordinary feature and its descriptor share a name. A PRIVATE_IMAGE
    feature is declared differently on purpose: herd_declare_feature() keeps its
    OBJECT library out of HERD_ENABLED_FEATURE_TARGETS, so no product attaches
    it and HERD_FEATURES cannot select it into a shipped image; its own private
    image links the objects explicitly. The runtime name therefore belongs to
    that private image, not to the CMake feature, and is bound through the
    OBJECTS sources that compile the descriptor. Every other shape must still
    agree by name.
    """
    bound: dict[str, ModuleDecl] = {}
    for name, decl in features.items():
        mod = modules.get(name)
        if mod is not None:
            bound[name] = mod
            continue
        if not decl.private_image:
            continue
        sources: set[Path] = set()
        for obj in decl.objects:
            if "$" in obj:
                continue
            sources.add((decl.path.parent / obj).resolve())
        matches = [m for m in modules.values() if m.path.resolve() in sources]
        if len(matches) == 1:
            bound[name] = matches[0]
    return bound


def check_manifest_and_dag(root: Path, report: Report, audit_poly_upstream: bool = True) -> tuple[dict[str, FeatureDecl], dict[str, ModuleDecl]]:
    r = report.result("manifest_and_dag_sync")
    features = parse_feature_decls(root, report)
    modules = parse_module_decls(root)
    if not features:
        pass  # version 1 declares no feature; the empty set is a legal configuration
    bound = feature_module_binding(features, modules)
    for name, decl in features.items():
        mod = bound.get(name)
        if mod is None:
            r.add(False, f"{rel(decl.path, root)}: declared feature '{name}' has no HERD_MODULE")
            continue
        if set(decl.depends) != set(mod.requires):
            r.add(False, f"{name}: CMake DEPENDS {decl.depends} != C++ requires {mod.requires}")
    owned = {(m.path, m.name) for m in bound.values()}
    for name, mod in modules.items():
        if (mod.path, mod.name) not in owned:
            r.add(False, f"{rel(mod.path, root)}: HERD_MODULE '{name}' has no herd_declare_feature")
    dspark = root / "features/dspark-q4km/CMakeLists.txt"
    if dspark.is_file():
        pins = dict(re.findall(r'"([^";]+);([a-f0-9]{64})"', read_text(dspark)))
        required = {"src/poly/engine.cpp", "src/poly/engine.hpp", "src/poly/main.cpp", "src/poly/runtime.hpp",
                    "src/poly/inkling2.cpp", "src/poly/inkling2.cu", "src/poly/inkling2.hpp"}
        r.add(set(pins) == required, "dspark-q4km must pin its upstream loader and private ABI")
        for name in sorted(required & pins.keys()) if audit_poly_upstream else ():
            source = root / "third_party/upstream/engine" / name
            r.add(source.is_file() and hashlib.sha256(source.read_bytes()).hexdigest() == pins[name],
                  f"dspark-q4km: upstream {name} changed; re-audit the loader and dispatch")
    graph = {name: decl.depends for name, decl in features.items()}
    for name, deps in graph.items():
        for dep in deps:
            if dep not in graph:
                r.add(False, f"feature '{name}' depends on unknown feature '{dep}'")
    order, err = topo_sort(graph)
    if err:
        r.add(False, f"dependency graph is not a DAG: {err}")
    return features, modules


def check_default_enabled_sync(
    root: Path,
    report: Report,
    features: dict[str, FeatureDecl],
    modules: dict[str, ModuleDecl],
) -> None:
    r = report.result("default_enabled_sync")
    if not features:
        pass  # version 1 declares no feature; the empty set is a legal configuration
        return
    bound = feature_module_binding(features, modules)
    for name, decl in sorted(features.items()):
        mod = bound.get(name)
        if mod is None:
            r.add(False, f"{name}: missing HERD_MODULE declaration")
            continue
        if modules.get(name) is None:
            # Bound through a PRIVATE_IMAGE's OBJECTS sources: CMake DEFAULT
            # decides whether that private image's objects are built at all,
            # while default_enabled decides whether the image arms the module
            # once linked. The two are separate decisions for a private image
            # and are deliberately not forced to be equal.
            continue
        if decl.default != mod.default:
            r.add(
                False,
                f"{name}: CMake DEFAULT {'ON' if decl.default else 'OFF'} ({rel(decl.path, root)}) "
                f"!= C++ HERD_MODULE default_enabled={'true' if mod.default else 'false'} ({rel(mod.path, root)})",
            )


def check_cet_flag_discipline(root: Path, report: Report) -> None:
    r = report.result("cet_flag_discipline")
    hfm_path = root / "cmake/HerdFeatureModule.cmake"
    if not hfm_path.exists():
        r.add(False, "cmake/HerdFeatureModule.cmake does not exist")
        return
    hfm = strip_cmake_comments(read_text(hfm_path))

    m_cet = re.search(
        r"function\s*\(\s*_herd_apply_cet_flag\b(.*?)endfunction\s*\(\s*\)",
        hfm,
        re.S | re.I,
    )
    if not m_cet:
        r.add(False, "cmake/HerdFeatureModule.cmake: missing _herd_apply_cet_flag helper")
    else:
        body = m_cet.group(1)
        if "-fcf-protection=none" not in body or "CMAKE_SYSTEM_PROCESSOR" not in body:
            r.add(False, "_herd_apply_cet_flag must apply arch-guarded -fcf-protection=none")

    m_decl = re.search(
        r"function\s*\(\s*herd_declare_feature\b(.*?)endfunction\s*\(\s*\)",
        hfm,
        re.S | re.I,
    )
    if not m_decl or "_herd_apply_cet_flag" not in m_decl.group(1):
        r.add(False, "herd_declare_feature must call _herd_apply_cet_flag on feature OBJECT targets")

    m_hook = re.search(
        r"function\s*\(\s*herd_apply_upstream_hook_flags\b(.*?)endfunction\s*\(\s*\)",
        hfm,
        re.S | re.I,
    )
    if not m_hook:
        r.add(False, "cmake/HerdFeatureModule.cmake: missing herd_apply_upstream_hook_flags")
    else:
        hook_body = m_hook.group(1)
        m_arm = re.search(
            r"elseif\s*\([^\)]*(?:aarch64|arm64)[^\)]*\)(.*?)(?:else\s*\(|endif\s*\()",
            hook_body,
            re.S | re.I,
        )
        if not m_arm:
            r.add(False, "herd_apply_upstream_hook_flags: missing aarch64/arm64 branch")
        elif "-fcf-protection" in m_arm.group(1):
            r.add(False, "herd_apply_upstream_hook_flags passes -fcf-protection on ARM64/aarch64")

    core_cmake = root / "features/core/CMakeLists.txt"
    if not core_cmake.exists():
        r.add(False, "features/core/CMakeLists.txt does not exist")
    else:
        core_text = strip_cmake_comments(read_text(core_cmake))
        if "_herd_apply_cet_flag(herd_core)" not in core_text and not (
            "CMAKE_SYSTEM_PROCESSOR" in core_text and "-fcf-protection=none" in core_text
        ):
            r.add(False, "features/core/CMakeLists.txt must apply arch-guarded CET flag to herd_core")

    probes_cmake = root / "features/probes/CMakeLists.txt"
    if not probes_cmake.exists():
        r.add(False, "features/probes/CMakeLists.txt does not exist")
    else:
        probes_text = strip_cmake_comments(read_text(probes_cmake))
        if "_herd_apply_cet_flag" not in probes_text:
            r.add(False, "features/probes/CMakeLists.txt must apply _herd_apply_cet_flag to probe targets")

    if core_cmake.exists():
        orphan = strip_cmake_comments(read_text(core_cmake))
        if "herd-orphan-seam-test" not in orphan or (
            "_herd_apply_cet_flag(herd-orphan-seam-test)" not in orphan
            and "-fcf-protection=none" not in orphan
        ):
            r.add(False, "features/core/CMakeLists.txt must apply arch-guarded CET flag to herd-orphan-seam-test")


def check_no_autoload_single_owner(root: Path, report: Report) -> None:
    r = report.result("no_autoload_single_owner")
    feature_root = root / "features"
    if not feature_root.exists():
        r.add(False, "features/ does not exist")
        return
    owner = (feature_root / "core/src/herd_patch.cpp").resolve()
    owner_hits = False
    for path in sorted(walk_files(feature_root, SOURCE_SUFFIXES)):
        rp = rel(path, root)
        # Skip test files and probe diagnostics; check module runtime sources/headers.
        if "/tests/" in f"/{rp}" or rp.startswith("features/probes/"):
            continue
        code = sanitize_cpp(read_text(path), blank_strings=False)
        if "HERD_NO_AUTOLOAD" in code:
            if path.resolve() == owner:
                owner_hits = True
            else:
                r.add(False, f"{rp}: checks HERD_NO_AUTOLOAD outside features/core/src/herd_patch.cpp")
    if not owner_hits:
        r.add(False, "features/core/src/herd_patch.cpp does not check HERD_NO_AUTOLOAD")


def check_cxx_werror_and_hygiene(root: Path, report: Report) -> None:
    r = report.result("cxx_werror_and_hygiene")

    # 1. No `struct llm_graph_result` forward declaration in features/ (upstream defines `class`).
    feature_root = root / "features"
    if feature_root.exists():
        for path in sorted(walk_files(feature_root, SOURCE_SUFFIXES)):
            clean = sanitize_cpp(read_text(path), blank_strings=True)
            if re.search(r"\bstruct\s+llm_graph_result\b", clean):
                r.add(False, f"{rel(path, root)}: mismatched tag `struct llm_graph_result` (upstream uses class)")

    # 2. No function-pointer reinterpret_cast in features/reader/ (avoids -Wcast-function-type).
    reader_root = root / "features/reader"
    if reader_root.exists():
        for path in sorted(walk_files(reader_root, SOURCE_SUFFIXES)):
            clean = sanitize_cpp(read_text(path), blank_strings=True)
            if re.search(r"reinterpret_cast\s*<\s*set_mask_fn\s*>", clean):
                r.add(False, f"{rel(path, root)}: reinterpret_cast<set_mask_fn> triggers -Wcast-function-type")
            if re.search(r"reinterpret_cast\s*<\s*[^>]+\(\s*\*\s*\)\s*\(", clean):
                r.add(False, f"{rel(path, root)}: function-pointer reinterpret_cast triggers -Wcast-function-type")

    # 5. cmake/HerdFeatureModule.cmake validates unknown HERD_FEATURES tokens in herd_finalize_features
    #    and expands transitive DEPENDS in herd_attach_features.
    hfm_path = root / "cmake/HerdFeatureModule.cmake"
    if hfm_path.exists():
        hfm = strip_cmake_comments(read_text(hfm_path))
        m_fin = re.search(
            r"function\s*\(\s*herd_finalize_features\b(.*?)endfunction\s*\(\s*\)",
            hfm,
            re.S | re.I,
        )
        if not m_fin or "_HERD_FEATURES_REF_NAMES" not in m_fin.group(1) or "HERD_FEATURE_DECLARED_" not in m_fin.group(1):
            r.add(False, "herd_finalize_features must reject unknown feature tokens from HERD_FEATURES")
        m_att = re.search(
            r"function\s*\(\s*herd_attach_features\b(.*?)endfunction\s*\(\s*\)",
            hfm,
            re.S | re.I,
        )
        if not m_att or "_herd_expand_feature_deps" not in m_att.group(1):
            r.add(False, "herd_attach_features must expand transitive DEPENDS via _herd_expand_feature_deps")
        if m_att:
            m_all_attach = re.search(
                r"if\s*\(\s*NOT\s+AF_MODULES\b(.*?)else\s*\(",
                m_att.group(1),
                re.S | re.I,
            )
            if not m_all_attach:
                r.add(False, "herd_attach_features: missing no-MODULES direct attach branch")
            else:
                attach_all = m_all_attach.group(1)
                if "target_link_libraries(${target} PRIVATE herd::core)" not in attach_all:
                    r.add(False, "herd_attach_features must link herd::core directly when MODULES is omitted")
                if "HERD_ENABLED_FEATURE_TARGETS" not in attach_all:
                    r.add(False, "herd_attach_features must link HERD_ENABLED_FEATURE_TARGETS directly when MODULES is omitted")
        if re.search(r"add_library\s*\(\s*herd_features\s+INTERFACE\b", hfm, re.I):
            r.add(False, "herd_finalize_features must not create a herd_features INTERFACE aggregate")
        if "herd::features" in hfm:
            r.add(False, "cmake/HerdFeatureModule.cmake must not expose herd::features; OBJECT libraries need direct attachment")
        if re.search(r"if\s*\([^)]*\bNOT\s+HF_(?:OPTION|DEFAULT|SUMMARY)\s*(?:\)|\bOR\b|\bAND\b)", hfm, re.I | re.S):
            r.add(False, "herd_declare_feature must check definedness, not truthiness: DEFAULT OFF is legal")
        m_att_test = re.search(
            r"function\s*\(\s*herd_add_test\b(.*?)endfunction\s*\(\s*\)",
            hfm,
            re.S | re.I,
        )
        if not m_att_test:
            r.add(False, "cmake/HerdFeatureModule.cmake: missing herd_add_test")
        elif re.search(r"if\s*\([^)]*\bNOT\s+HT_(?:NAME|TARGET|SOURCES)\s*(?:\)|\bOR\b|\bAND\b)", m_att_test.group(1), re.I | re.S):
            r.add(False, "herd_add_test must check definedness, not truthiness, for required arguments")
        m_exp = re.search(
            r"function\s*\(\s*_herd_expand_feature_deps\b(.*?)endfunction\s*\(\s*\)",
            hfm,
            re.S | re.I,
        )
        if not m_exp or "HERD_FEATURE_DEPENDS_" not in m_exp.group(1):
            r.add(False, "_herd_expand_feature_deps must traverse HERD_FEATURE_DEPENDS_*")


def check_dependency_direction(root: Path, report: Report) -> None:
    r = report.result("dependency_direction")
    for cmake_file in sorted((root / "modules").rglob("CMakeLists.txt")):
        text = strip_cmake_comments(read_text(cmake_file))
        for bad in [r"herd::core", r"\bherd_core\b", r"herd::features", r"\bherd_seams\b"]:
            if re.search(bad, text):
                r.add(False, f"{rel(cmake_file, root)}: L1/product links {bad}")
        if re.search(r"#include\s*<herd/patch\.hpp>", text):
            r.add(False, f"{rel(cmake_file, root)}: mentions herd/patch.hpp")
    for path in walk_files(root / "modules", SOURCE_SUFFIXES):
        text = sanitize_cpp(read_text(path))
        if re.search(r"#include\s*<herd/patch\.hpp>", text):
            r.add(False, f"{rel(path, root)}: pure module includes <herd/patch.hpp>")
    phase_root = root / "features/phase"
    if phase_root.exists():
        for path in walk_files(phase_root, SOURCE_SUFFIXES):
            text = read_text(path)
            if "buffer_station.hpp" in sanitize_cpp(text):
                r.add(False, f"{rel(path, root)}: phase still includes buffer_station.hpp")
            if "HERD_RELEASE_AVAILABLE" in sanitize_cpp(text):
                r.add(False, f"{rel(path, root)}: phase still mentions HERD_RELEASE_AVAILABLE")
    for name in ["CMakeLists.txt", "apps.cmake"]:
        path = root / "modules" / name
        if path.exists():
            text = re.sub(r"#.*", "", read_text(path))
            if re.search(r"foreach\s*\([^)]*(?:tq-compose|llama-corpus|tq_logits_compose|tq_batch_compose)", text, re.I | re.S):
                r.add(False, f"modules/{name}: hardcoded product attach foreach remains")
    root_cmake = root / "CMakeLists.txt"
    if root_cmake.exists():
        text = read_text(root_cmake)
        if re.search(r"if\s*\(\s*TARGET\s+tq_reader_", text):
            r.add(False, "root CMakeLists.txt has trailing if(TARGET tq_reader_*) retrofit block")


INCLUDE_DIR_KEYWORDS = {"PUBLIC_INCLUDE_DIRS", "PRIVATE_INCLUDE_DIRS", "include_directories",
                        "target_include_directories"}


def expand_cmake_dir(token: str, root: Path, here: Path, local: dict[str, str]) -> Path | None:
    """Resolve one include-path token the way CMake would for this file."""
    token = token.strip().strip('"')
    if not token or token.startswith("$<"):
        return None
    # Scope keywords are uppercase in this tree; a lower-case `private` is the
    # directory features/leapquant-v3/private, not the PRIVATE keyword.
    if token in {"PUBLIC", "PRIVATE", "INTERFACE", "SYSTEM", "AFTER", "BEFORE"}:
        return None

    def substitute(match: re.Match[str]) -> str:
        name = match.group(1)
        if name in local:
            return local[name]
        if name == "CMAKE_CURRENT_SOURCE_DIR" or name == "CMAKE_CURRENT_LIST_DIR":
            return str(here)
        if name in {"PROJECT_SOURCE_DIR", "CMAKE_SOURCE_DIR", "CMAKE_CURRENT_LIST_DIR"}:
            return str(root)
        if name == "HERD_UPSTREAM_DIR":
            return str(root / "third_party/upstream")
        if name == "HERD_UPSTREAM_ENGINE_DIR":
            return str(root / "third_party/upstream/engine")
        return match.group(0)

    expanded = token
    for _ in range(5):
        if "${" not in expanded:
            break
        expanded = re.sub(r"\$\{([A-Za-z0-9_]+)\}", substitute, expanded)
    if "${" in expanded or "$<" in expanded:
        return None
    candidate = Path(expanded)
    if not candidate.is_absolute():
        candidate = here / candidate
    try:
        candidate = candidate.resolve()
    except OSError:
        return None
    return candidate if candidate.is_dir() else None


def cmake_include_roots(root: Path) -> list[Path]:
    """Include roots the build files actually hand the compiler.

    Private and reference targets reach headers through three shapes the
    directory-name heuristic never saw: the pinned engine's src/poly and
    include trees, sibling feature includes such as ../../kv-runtime/p1-trace,
    and a feature's own private/ directory. Each is declared in a
    target_include_directories() or a feature's *_INCLUDE_DIRS list, so the
    declared lists are what get resolved here.
    """
    roots: list[Path] = []
    seen: set[Path] = set()
    for cmake in sorted(walk_files(root)):
        if cmake.name != "CMakeLists.txt" and cmake.suffix != ".cmake":
            continue
        text = strip_cmake_comments(read_text(cmake))
        local: dict[str, str] = {}
        for m in re.finditer(r'(?m)^\s*set\s*\(\s*([A-Za-z0-9_]+)\s+"?([^"\s\)]+)"?\s*\)', text):
            local[m.group(1)] = m.group(2)
        tokens: list[str] = []
        for m in re.finditer(r"target_include_directories\s*\(([^)]*)\)", text):
            tokens.extend(m.group(1).split())
        for keyword in INCLUDE_DIR_KEYWORDS:
            for m in re.finditer(r"\b" + keyword + r"\b([^)]*)", text):
                body = m.group(1)
                tokens.extend(re.split(r"\s+", body))
        for token in tokens:
            resolved = expand_cmake_dir(token, root, cmake.parent, local)
            if resolved is None or resolved in seen:
                continue
            seen.add(resolved)
            roots.append(resolved)
    return roots


def brace_balance(clean: str) -> tuple[int, list[tuple[int, str]]]:
    """Brace depth over a TU, tracking each #if/#else/#endif branch separately.

    Counting the text linearly is wrong for a guarded function pair, e.g.
    features/hachiware/private/qwen35_capture_observer.cpp declares
    eval_impl(...) { under the diagnostics branch and eval(...) { under the
    #else; only one of the two opens in any configuration. Each branch is
    measured from the depth at its #if, and every branch must end at the same
    depth, which is the depth after #endif.
    """
    depth = 0
    frames: list[dict] = []
    problems: list[tuple[int, str]] = []
    for lineno, line in enumerate(clean.splitlines(), 1):
        s = line.strip()
        if re.match(r"^#\s*(if|ifdef|ifndef)\b", s):
            frames.append({"base": depth, "ends": [], "else": False, "line": lineno})
            continue
        if re.match(r"^#\s*(else|elif)\b", s) and frames:
            frame = frames[-1]
            frame["ends"].append(depth)
            frame["else"] = frame["else"] or bool(re.match(r"^#\s*else\b", s))
            depth = frame["base"]
            continue
        if re.match(r"^#\s*endif\b", s) and frames:
            frame = frames.pop()
            frame["ends"].append(depth)
            if not frame["else"]:
                # The implicit "no branch taken" alternative ends where #if began.
                frame["ends"].append(frame["base"])
            if len(set(frame["ends"])) > 1:
                problems.append(
                    (frame["line"], f"#if/#else branches leave different brace depths {frame['ends']}")
                )
            depth = frame["ends"][-1]
            continue
        depth += s.count("{") - s.count("}")
        if depth < 0:
            problems.append((lineno, "extra '}'"))
            depth = 0
    return depth, problems


def check_cxx(root: Path, report: Report) -> None:
    r = report.result("cxx_includes_and_balance")
    source_files = list(walk_files(root / "features", SOURCE_SUFFIXES)) if (root / "features").exists() else []
    for extra in ["modules/reader", "modules/batch-compose"]:
        base = root / extra
        if base.exists():
            source_files.extend(walk_files(base, SOURCE_SUFFIXES))
    if not source_files:
        r.add(False, "no feature source files found")
    include_roots: list[Path] = []
    for base in [root / "features", root / "modules"]:
        if base.exists():
            for d, dirs, _files in os.walk(base):
                dirs[:] = [x for x in dirs if not skipped_dir(x)]
                if Path(d).name == "include":
                    include_roots.append(Path(d))
    # Declared include directories are what the compiler is actually given;
    # the directory-name pass above cannot see the engine's src/poly tree or a
    # sibling feature's shared headers.
    for extra in cmake_include_roots(root):
        include_roots.append(extra)
    for path in sorted(set(source_files)):
        text = sanitize_cpp(read_text(path), blank_strings=False)
        for m in re.finditer(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]', text, re.M):
            kind, inc = m.group(1), m.group(2)
            if kind == "<" and not (inc.startswith("herd/") or inc.startswith("tq/")):
                continue
            if kind == '"' and UPSTREAM_LOCAL_HEADERS.match(inc):
                continue
            found = False
            if kind == '"' and (path.parent / inc).exists():
                found = True
            if not found:
                for root_inc in include_roots:
                    if (root_inc / inc).exists():
                        found = True
                        break
            if not found:
                r.add(False, f"{rel(path, root)}: unresolved include {kind}{inc}{'>' if kind == '<' else '\"'}")
        clean = sanitize_cpp(read_text(path), blank_strings=True)
        if_depth = 0
        for lineno, line in enumerate(clean.splitlines(), 1):
            s = line.strip()
            if re.match(r"^#\s*(if|ifdef|ifndef)\b", s):
                if_depth += 1
            elif re.match(r"^#\s*endif\b", s):
                if_depth -= 1
                if if_depth < 0:
                    r.add(False, f"{rel(path, root)}:{lineno}: unmatched #endif")
                    if_depth = 0
        if if_depth != 0:
            r.add(False, f"{rel(path, root)}: unbalanced preprocessor (depth {if_depth})")
        brace_depth, problems = brace_balance(clean)
        for lineno, message in problems:
            r.add(False, f"{rel(path, root)}:{lineno}: {message}")
        if brace_depth != 0:
            r.add(False, f"{rel(path, root)}: unbalanced braces (depth {brace_depth})")


def check_test_contract_substrings(root: Path, report: Report) -> None:
    r = report.result("test_contract_substrings")
    src = root / "features/reader/src"
    joined = "\n".join(read_text(p) for p in sorted(src.glob("*.cpp"))) if src.exists() else ""
    required = [
        "REFUSED",
        "emitter cannot express",
        "HERD_READER_EMIT_NOW asks for a layer's attention to be",
        "nothing was replaced",
        "was asked to REPLACE attention",
        "Missing, in build order",
    ]
    for text in required:
        if text not in joined:
            r.add(False, f"missing exact stderr substring: {text!r}")


def parse_spec(spec: str | None, names: list[str], defaults: dict[str, bool]) -> tuple[list[str], set[str], str | None]:
    tokens = [t.strip() for t in re.split(r"[,\s;]+", (spec or "default").strip()) if t.strip()]
    base = "default"
    ops: list[tuple[str, str]] = []
    explicit_excluded: set[str] = set()
    if tokens:
        first = tokens[0]
        if first in {"all", "default", "none", "off"}:
            base = "none" if first == "off" else first
            rest = tokens[1:]
        elif first.startswith(("+", "-")):
            rest = tokens
        else:
            base = "explicit"
            rest = tokens
        for tok in rest:
            if tok in {"all", "default", "none", "off"}:
                # Left-to-right evaluation: a later base word is an override.
                # HERD_MODULES="${HERD_MODULES},none,+phase" must win over the
                # inherited spec instead of being rejected or layered on top.
                base = "none" if tok == "off" else tok
                ops.clear()
                explicit_excluded.clear()
                continue
            if tok.startswith("+"):
                if not tok[1:]:
                    return [], explicit_excluded, "empty + token"
                ops.append(("add", tok[1:]))
            elif tok.startswith("-"):
                if not tok[1:]:
                    return [], explicit_excluded, "empty - token"
                ops.append(("sub", tok[1:]))
                explicit_excluded.add(tok[1:])
            else:
                ops.append(("add", tok))
    selected: set[str] = set()
    if base == "all":
        selected = set(names)
    elif base == "default":
        selected = {n for n in names if defaults.get(n, False)}
    elif base == "explicit":
        selected = set()
    else:
        selected = set()
    for kind, name in ops:
        if name not in names:
            return [], explicit_excluded, f"unknown module '{name}'"
        if kind == "add":
            selected.add(name)
        else:
            selected.discard(name)
    changed = True
    while changed:
        changed = False
        for name in list(selected):
            for dep in DEPENDENCY_GRAPH.get(name, []):
                if dep not in NAMES:
                    return [], explicit_excluded, f"module '{name}' requires '{dep}', which is not compiled in"
                if dep in explicit_excluded:
                    return [], explicit_excluded, f"module '{name}' requires '{dep}', which was explicitly excluded"
                if dep not in selected:
                    selected.add(dep)
                    changed = True
    order, err = topo_sort({name: DEPENDENCY_GRAPH.get(name, []) for name in selected})
    if err:
        return [], explicit_excluded, err
    return order, explicit_excluded, None


DEPENDENCY_GRAPH: dict[str, list[str]] = {}
NAMES: list[str] = []


def check_selector_model(root: Path, report: Report, features: dict[str, FeatureDecl]) -> None:
    r = report.result("selector_spec_model")
    global DEPENDENCY_GRAPH, NAMES
    NAMES = sorted(features)
    DEPENDENCY_GRAPH = {name: decl.depends for name, decl in features.items()}
    defaults = {name: decl.default for name, decl in features.items()}
    required = set()
    missing = required - set(NAMES)
    if missing:
        r.add(False, "missing expected features: " + ", ".join(sorted(missing)))
        return
    valid = {
        "default": lambda s: set(s) == {n for n in NAMES if defaults[n]},
        "all": lambda s: set(s) == set(NAMES),
        "none": lambda s: not s,
        **{name: (lambda s, name=name: name in s) for name in NAMES},
    }
    for spec, predicate in valid.items():
        order, _excluded, err = parse_spec(spec, NAMES, defaults)
        if err:
            r.add(False, f"spec {spec!r} unexpectedly failed: {err}")
        elif not predicate(order):
            r.add(False, f"spec {spec!r} resolved to {order}")
    for spec in ["does-not-exist"]:
        _order, _excluded, err = parse_spec(spec, NAMES, defaults)
        if err is None:
            r.add(False, f"spec {spec!r} should fail closed")


def check_reader_install_header_closure(root: Path, report: Report) -> None:
    """The installed TQReader headers must form a ggml-free include closure."""
    r = report.result("reader_install_header_closure")
    cmake = root / "modules/reader/CMakeLists.txt"
    if not cmake.exists():
        r.add(False, "modules/reader/CMakeLists.txt does not exist")
        return
    text = strip_cmake_comments(read_text(cmake))
    m = re.search(r"install\s*\(\s*DIRECTORY\s+include/[^)]*\)", text, re.S)
    if not m:
        r.add(False, "modules/reader/CMakeLists.txt: missing install(DIRECTORY include/ ...)")
        return
    block = m.group(0)
    patterns = [unquote(p) for p in re.findall(r'PATTERN\s+"([^"]+)"\s+EXCLUDE', block)]
    from fnmatch import fnmatch
    include_root = root / "modules/reader/include"
    all_files = {p.resolve() for p in include_root.rglob("*") if p.is_file()}
    installed = {
        p for p in all_files
        if not any(fnmatch(p.name, pattern) for pattern in patterns)
    }
    if not installed:
        r.add(False, "install(DIRECTORY include/) would ship no headers")
        return
    emitted = {p.relative_to(include_root).as_posix() for p in installed}
    if "tq/reader/graph_emit.h" not in emitted:
        r.add(False, "graph_emit.h is excluded; installed graph_station.h includes it")
    banned = re.compile(r"^(?:ggml|llama|dobby|hip|roc)", re.I)
    for header in sorted(installed):
        # blank_strings=True erases the path inside #include "...", so the
        # closure walk would see an empty include and never catch a broken one.
        code = sanitize_cpp(read_text(header), blank_strings=False)
        rel_header = header.relative_to(include_root).as_posix()
        for kind, inc in re.findall(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]', code, re.M):
            if banned.match(Path(inc).name):
                r.add(False, f"{rel_header}: installed header includes upstream {kind}{inc}>")
                continue
            if kind != '"':
                continue
            candidates = [header.parent / inc, include_root / inc]
            if not any(p.resolve() in installed for p in candidates):
                r.add(False, f"{rel_header}: local include \"{inc}\" is not in the installed header set")


def check_attach_target_type_discipline(root: Path, report: Report) -> None:
    """OBJECT features on PRIVATE static archives disappear; forbid that shape."""
    r = report.result("attach_target_type_discipline")
    hfm = root / "cmake/HerdFeatureModule.cmake"
    if not hfm.exists():
        r.add(False, "cmake/HerdFeatureModule.cmake does not exist")
    else:
        text = strip_cmake_comments(read_text(hfm))
        body = next(
            (m.group(1) for m in re.finditer(
                r"function\s*\(\s*herd_attach_features\b(.*?)endfunction\s*\(\s*\)",
                text, re.S | re.I)),
            "",
        )
        for token in ["STATIC_LIBRARY", "OBJECT_LIBRARY", "FATAL_ERROR"]:
            if token not in body:
                r.add(False, f"herd_attach_features missing {token} target-type guard")

    targets: dict[str, tuple[str, str]] = {}
    for cmake in sorted(root.rglob("CMakeLists.txt")):
        if any(skipped_dir(part) for part in cmake.parts):
            continue
        text = strip_cmake_comments(read_text(cmake))
        for m in re.finditer(r"\badd_(library|executable)\s*\(\s*([^\s\)]+)([^)]*)\)", text, re.I):
            kind, target, tail = m.group(1).lower(), m.group(2), m.group(3)
            if target.startswith("${") or target.startswith("$<"):
                continue
            typ = "EXECUTABLE" if kind == "executable" else ""
            if not typ:
                detected = re.match(r"\s*(STATIC|OBJECT|SHARED|MODULE|INTERFACE|UNKNOWN)\b", tail, re.I)
                typ = detected.group(1).upper() if detected else "UNKNOWN"
            targets[target] = (typ, f"{rel(cmake, root)}:{text[:m.start()].count(chr(10)) + 1}")
        for m in re.finditer(r"\bherd_attach_features\s*\(\s*([A-Za-z0-9_.\-+]+)", text):
            target = m.group(1)
            if target in {"target", "TARGET"}:
                continue
            target_type, loc = targets.get(target, ("MISSING", rel(cmake, root)))
            if target_type in {"STATIC", "OBJECT"}:
                r.add(False, f"{loc}: {target} is a {target_type}_LIBRARY and calls herd_attach_features")


def check_elf_retain_and_failclosed_fence(root: Path, report: Report) -> None:
    r = report.result("elf_retain_and_failclosed_fence")
    sources = {
        name: read_text(root / "features/core" / relpath)
        for name, relpath in [
            ("module.hpp", "include/herd/module.hpp"),
            ("patch.hpp", "include/herd/patch.hpp"),
            ("herd_patch.cpp", "src/herd_patch.cpp"),
        ]
        if (root / "features/core" / relpath).exists()
    }
    if len(sources) != 3:
        r.add(False, "core ELF sources are missing")
        return
    for name in ("module.hpp", "patch.hpp"):
        text = sources[name]
        for token in ["#ifndef HERD_ATTR_RETAIN", "__has_attribute(retain)", "HERD_ATTR_RETAIN , retain"]:
            if token not in text:
                r.add(False, f"{name}: missing {token}")
    for name, macro, section_token in [
        ("module.hpp", "HERD_MODULE", "HERD_MODULE_SECTION"),
        ("patch.hpp", "HERD_SEAM", "HERD_SEAM_SECTION"),
        ("patch.hpp", "HERD_MODULE_SEAM", "HERD_SEAM_SECTION"),
    ]:
        relevant = sources[name]
        if not re.search(r"#define\s+" + macro + r"\b[\s\S]{0,900}?used HERD_ATTR_RETAIN[\s\S]{0,200}?section\(" + section_token + r"\)", relevant):
            r.add(False, f"{name}: {macro} lost the retain/aligned(8)/section fence")
    for anchor in ["herd_seam_section_anchor", "herd_module_section_anchor"]:
        decl = anchor_declaration(sources["herd_patch.cpp"], anchor) or ""
        if "usedHERD_ATTR_RETAIN" not in re.sub(r"\s+", "", decl):
            r.add(False, f"herd_patch.cpp: anchor {anchor} lost HERD_ATTR_RETAIN")
    cpp = sources["herd_patch.cpp"]
    if not re.search(r"template\s*<\s*typename\s+Desc\s*>\s*(?:static\s+)?void\s+require_section_stride", cpp):
        r.add(False, "herd_patch.cpp: missing require_section_stride helper")
    for section in ["herd_modules", "herd_seams"]:
        if f'require_section_stride("{section}"' not in cpp:
            r.add(False, f"herd_patch.cpp: no stride check for {section}")
    seam_walk = cpp[cpp.find("require_section_stride(\"herd_seams\""):]
    # Require the abort in the true branch of `if (owner == nullptr)`, not merely
    # the tokens somewhere later. `if (false && owner == nullptr)` must not pass.
    if not re.search(
        r"if\s*\(\s*owner\s*==\s*nullptr\s*\)[\s\S]{0,400}?std::abort\s*\(\s*\)",
        seam_walk,
    ):
        r.add(False, "static seam with unknown module does not fail closed")
    orphan = root / "features/core/tests/herd_orphan_seam_test.cpp"
    if not orphan.exists():
        r.add(False, "features/core/tests/herd_orphan_seam_test.cpp is missing")
    core_cmake = root / "features/core/CMakeLists.txt"
    if not core_cmake.exists() or not re.search(r"add_test\s*\(\s*NAME\s+herd\.orphan_seam\b", read_text(core_cmake)):
        r.add(False, "herd.orphan_seam test is not registered in features/core/CMakeLists.txt")


def cmake_commands(text: str) -> list[tuple[str, str]]:
    """Return (command_name, paren_body) pairs, honoring strings and nesting."""
    found: list[tuple[str, str]] = []
    for match in re.finditer(r"(?m)^[ \t]*([A-Za-z_][A-Za-z0-9_]*)\s*\(", text):
        name = match.group(1)
        start = match.end() - 1
        depth = 0
        in_string = False
        escaped = False
        for i in range(start, len(text)):
            c = text[i]
            if in_string:
                if escaped:
                    escaped = False
                elif c == "\\":
                    escaped = True
                elif c == '"':
                    in_string = False
                continue
            if c == '"':
                in_string = True
            elif c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    found.append((name, text[start + 1:i]))
                    break
    return found


def positively_guards(condition: str, flag: str) -> bool:
    """True when `condition` can hold only if `flag` is true.

    `OR` makes the flag insufficient. A `NOT` of the flag, bare or inside
    one parenthesis group, negates it. `else` frames are never a positive guard.
    """
    if condition.startswith("NOT-GUARD:"):
        return False
    flat = re.sub(r"\s+", " ", condition)
    if re.search(r"\bOR\b", flat, re.I):
        return False
    negated = re.search(
        r"\bNOT\s+(?:" + re.escape(flag) + r"\b|\([^)]*\b" + re.escape(flag) + r"\b[^)]*\))",
        flat,
        re.I,
    )
    if negated:
        return False
    return re.search(r"\b" + re.escape(flag) + r"\b", flat) is not None


def guarded_by_flag(frames: list[str], flag: str) -> bool:
    return any(positively_guards(frame, flag) for frame in frames)


def config_includes_targets(config_in: Path) -> str | None:
    """Return the included *Targets.cmake name, if the include is unconditional."""
    text = strip_cmake_comments(read_text(config_in))
    included: str | None = None
    frames: list[str] = []
    for name, body in cmake_commands(text):
        low = name.lower()
        if low == "if":
            frames.append(body)
        elif low == "elseif" and frames:
            frames[-1] = body
        elif low == "else" and frames:
            frames[-1] = "NOT-GUARD:" + frames[-1]
        elif low == "endif" and frames:
            frames.pop()
        elif low == "include" and not frames:
            m = re.search(r"/([A-Za-z0-9_]*Targets\.cmake)", body)
            if m:
                included = m.group(1)
    return included


def check_config_export_gate_parity(root: Path, report: Report) -> None:
    """A Config that includes *Targets.cmake must not install without that export.

    TQ_HERD_INSTALL_EXPORTS defaults OFF. Installing the Config while gating
    install(EXPORT) behind that flag makes find_package fail on every default
    install. The Config install and the export install must share the gate.
    """
    r = report.result("config_export_gate_parity")
    flag = "TQ_HERD_INSTALL_EXPORTS"
    for cmake in sorted((root / "modules").rglob("CMakeLists.txt")):
        text = strip_cmake_comments(read_text(cmake))
        frames: list[str] = []
        exports: dict[str, list[bool]] = defaultdict(list)
        configs: list[tuple[str, bool]] = []
        for name, body in cmake_commands(text):
            low = name.lower()
            if low == "if":
                frames.append(body)
            elif low == "elseif" and frames:
                frames[-1] = body
            elif low == "else" and frames:
                frames[-1] = "NOT-GUARD:" + frames[-1]
            elif low == "endif" and frames:
                frames.pop()
            elif low == "install":
                gated = guarded_by_flag(frames, flag)
                if re.match(r"\s*EXPORT\b", body, re.I):
                    for export_name in re.findall(r"\b([A-Za-z0-9_]+)Targets\b", body):
                        exports[export_name].append(gated)
                elif re.match(r"\s*FILES\b", body, re.I):
                    for token in re.findall(r"[A-Za-z0-9_]*Config\.cmake\b", body):
                        configs.append((token, gated))
        if not configs:
            continue
        where = rel(cmake, root)
        for token, config_gated in configs:
            pkg = token[: -len("Config.cmake")]
            config_in = next(cmake.parent.rglob(f"{pkg}Config.cmake.in"), None)
            if config_in is None or config_includes_targets(config_in) is None:
                continue
            pkg_exports = exports.get(pkg, [])
            if not pkg_exports:
                r.add(False, f"{where}: {token} includes {pkg}Targets.cmake but no install(EXPORT) exists")
            elif any(pkg_exports) != all(pkg_exports):
                r.add(False, f"{where}: install(EXPORT {pkg}Targets) is inconsistently gated by {flag}")
            elif config_gated != pkg_exports[0]:
                r.add(
                    False,
                    f"{where}: {token} and install(EXPORT {pkg}Targets) disagree on the {flag} gate",
                )


def check_standalone_upstream_paths(root: Path, report: Report) -> None:
    """Nested projects must not read upstream through CMAKE_SOURCE_DIR.

    `cmake -S modules` and `cmake -S modules/reader` set CMAKE_SOURCE_DIR to
    that directory, so `${CMAKE_SOURCE_DIR}/third_party/upstream` does not
    exist. HERD_UPSTREAM_DIR, falling back to CMAKE_CURRENT_SOURCE_DIR, does.
    """
    r = report.result("standalone_modules_upstream_paths")
    modules = root / "modules"
    for path in sorted(modules.rglob("*")):
        if path.suffix not in {".cmake", ".txt"} and path.name != "CMakeLists.txt":
            continue
        if any(skipped_dir(part) for part in path.parts):
            continue
        text = strip_cmake_comments(read_text(path))
        for i, line in enumerate(text.splitlines(), 1):
            if re.search(r"\$\{?CMAKE_SOURCE_DIR\}?/third_party", line):
                r.add(False, f"{rel(path, root)}:{i}: CMAKE_SOURCE_DIR/third_party breaks standalone configure")
    reader = modules / "reader/CMakeLists.txt"
    if reader.exists():
        text = strip_cmake_comments(read_text(reader))
        if not re.search(
            r"if\s*\(\s*NOT\s+HERD_UPSTREAM_DIR\s*\)[\s\S]{0,300}?CMAKE_CURRENT_SOURCE_DIR[\s\S]{0,200}?third_party/upstream",
            text,
        ):
            r.add(False, "modules/reader/CMakeLists.txt: missing HERD_UPSTREAM_DIR fallback from CMAKE_CURRENT_SOURCE_DIR")


def kahn_by_index(names: list[str], deps: dict[str, list[str]]) -> list[str] | None:
    """Kahn where the ready set is ordered by available-list index, like std::set."""
    indeg = {name: 0 for name in names}
    children: dict[str, list[str]] = defaultdict(list)
    for name, reqs in deps.items():
        for dep in reqs:
            if dep not in indeg:
                return None
            indeg[name] += 1
            children[dep].append(name)
    ready = {i for i, name in enumerate(names) if indeg[name] == 0}
    order: list[str] = []
    while ready:
        index = min(ready)
        ready.remove(index)
        name = names[index]
        order.append(name)
        for child in children.get(name, []):
            indeg[child] -= 1
            if indeg[child] == 0:
                ready.add(names.index(child))
    return order if len(order) == len(names) else None


def check_cpp_diamond_fixture(root: Path, report: Report) -> None:
    """The diamond fixture's assertions must match the index-ordered Kahn walk.

    available order is the vector order. Ties emit the lower index, not the
    alphabetically smaller name. Parsing the fixture and replaying that walk
    catches a comment that drifted from the assertion.
    """
    r = report.result("cpp_diamond_fixture_parity")
    path = root / "features/core/tests/herd_module_loader_test.cpp"
    if not path.exists():
        r.add(False, "herd_module_loader_test.cpp is missing")
        return
    text = sanitize_cpp(read_text(path), blank_strings=False)
    requires = {}
    for name, raw in re.findall(
            r"const\s+char\s*\*\s*(\w+)_requires\s*\[\]\s*=\s*\{([^}]*)\}", text):
        requires[name] = re.findall(r'"([^"]+)"', raw)
    block = re.search(
        r"std::vector<herd::ModuleGraphNode>\s+diamond\s*=\s*\{(.*?)\};(.*?)\n\s*\}",
        text, re.S)
    if not block:
        r.add(False, "diamond fixture block not found")
        return
    names = re.findall(r'node\(\s*"([^"]+)"', block.group(1))
    if not names:
        r.add(False, "diamond fixture declares no nodes")
        return
    deps = {name: requires.get(name, []) for name in names}
    order = kahn_by_index(names, deps)
    if order is None:
        r.add(False, f"diamond fixture {names} does not resolve: {deps}")
        return
    assertions = re.findall(
        r"contains_in_order\(\s*result\.ordered_modules\s*,\s*\{([^}]*)\}\s*\)",
        block.group(2))
    if not assertions:
        r.add(False, "diamond fixture has no contains_in_order assertions")
        return
    positions = {name: i for i, name in enumerate(order)}
    for raw in assertions:
        expected = re.findall(r'"([^"]+)"', raw)
        if any(name not in positions for name in expected):
            r.add(False, f"assertion {expected} names a node absent from {order}")
            continue
        indexes = [positions[name] for name in expected]
        if indexes != sorted(indexes):
            r.add(False, f"assertion {expected} contradicts available-order Kahn result {order}")


def check_reader_base_target_failclosed(root: Path, report: Report) -> None:
    r = report.result("reader_base_target_failclosed")
    cmake = root / "features/reader/CMakeLists.txt"
    if not cmake.exists():
        r.add(False, "features/reader/CMakeLists.txt does not exist")
        return
    text = strip_cmake_comments(read_text(cmake))
    if not re.search(
        r"if\s*\(\s*HERD_FEATURE_READER_ENABLED\s+AND\s+NOT\s+TARGET\s+tq_reader\s+AND\s+NOT\s+TARGET\s+TQReader::reader\s*\)"
        r"[\s\S]{0,400}?FATAL_ERROR",
        text,
        re.I,
    ):
        r.add(False, "reader feature does not fail closed when TQReader::reader is trimmed away")


def check_batch_copy_draft_abi_pin(root: Path, report: Report, audit_poly_upstream: bool = True) -> None:
    r = report.result("batch_copy_draft_abi_pin")
    cmake = root / "features/batch-copy-draft/CMakeLists.txt"
    if not cmake.is_file():
        return  # --root can point at an independent fixture checkout.
    pins = dict(re.findall(r'"([^";]+);([a-f0-9]{64})"', read_text(cmake)))
    required = {"src/poly/main.cpp", "src/poly/engine.cpp", "src/poly/engine.hpp",
                "src/spec/suffix_drafter.cpp", "include/strata/spec/suffix_drafter.hpp"}
    r.add(set(pins) == required, "batch-copy-draft must pin the BGEN slot ABI, paired verifier and suffix drafter")
    for name in sorted(required & pins.keys()) if audit_poly_upstream else ():
        source = root / "third_party/upstream/engine" / name
        r.add(source.is_file() and hashlib.sha256(source.read_bytes()).hexdigest() == pins[name],
              f"batch-copy-draft: upstream {name} changed; re-audit the BGEN seam ABI")


def check_grouped_moe_abi_pin(root: Path, report: Report, audit_poly_upstream: bool = True) -> None:
    r = report.result("grouped_moe_abi_pin")
    cmake = root / "features/grouped-moe/CMakeLists.txt"
    if not cmake.is_file():
        return
    pins = dict(re.findall(r'"([^";]+);([a-f0-9]{64})"', read_text(cmake)))
    required = {"src/poly/engine.cpp", "src/poly/engine.hpp", "src/poly/qwen35.cpp", "src/poly/qwen35.hpp",
                "src/poly/kernels.cu", "src/kernels/cuda/native_mmvq.cu", "src/kernels/cuda/iq_kernels.cu",
                "include/strata/kernels/native_mmvq.hpp", "src/poly/mmq.hpp", "src/poly/mmq_own.cu",
                "include/strata/kernels/iq_kernels.hpp", "src/kernels/cuda/i8_mma.cu",
                "src/kernels/cuda/i8_mma.cuh", "src/kernels/cuda/i8_expert.cuh"}
    r.add(set(pins) == required, "grouped-moe must pin its upstream host and quant reduction contracts")
    for name in sorted(required & pins.keys()) if audit_poly_upstream else ():
        source = root / "third_party/upstream/engine" / name
        r.add(source.is_file() and hashlib.sha256(source.read_bytes()).hexdigest() == pins[name],
              f"grouped-moe: upstream {name} changed; re-audit the dispatch and reduction order")

    # Reviewed grouped-MoE feature sources (ROCm epilogue + CUDA Inkling + LM-head test), separate from upstream ABI pins.
    feature_pins = {
        "CMakeLists.txt": "7535e005fe37318fad8c683235b87b6bef71cf4741217391676df19cf8a8a7aa",
        "src/decode.hip": "e961477948523cef38f3658c3b21d496d9902b8e8f7f663157b7a6897371cd97",
        "src/decode.hpp": "8375bf3b9f4a5d72d1073e180c0085f440bae311971c196e4a5b162107ff5a10",
        "src/epilogue.cuh": "4d4076bf40fb1f37d47a121677cba9f82db6d3a3594cf3f7fecebff2080e46f5",
        "src/grouped.hip": "d08f99ec4ccdd443f356ea38b5a5b9766b6223fae9f4b4e19d096dd3850def36",
        "src/grouped.hpp": "dbce848ec415003f43f82663a6978f8b10176579b613d9e21ef8c89e1eb0a40f",
        "src/hook_pad.hpp": "4430e0714e0aa0c4f48359fa8cd6617a16e87d43cf1443179a62889e39d520b7",
        "src/prefill.hip": "721e49f5f85c03cb0df51d45d819fb3fda0cf01b7b44047a4c653a56146039c0",
        "src/prefill.hpp": "33de3f375f11bbf02f71aaa195683e01d45b2ad5f8890bd76a525f89507bae2d",
        "src/seams.cpp": "d84d3b862aed75f3fa1757a3f4e48d53b38597f5c1f2a6b80b5a740774489ce5",
        "tests/decode.hip": "c352a098d43780fbf9a1f0c5249a64f984562fb830a000bdcc049c82bfec131c",
        "tests/lin_pair.cpp": "2654a2058f388009961c5628316ac3998222f723c88a24738929656b65631990",
        "tests/lm_head.cu": "b3cf75e19f10ad8f138dd112c8af4e7572e37a440e5fef9b8f299c65b9dae446",
        "tests/parity.hip": "e1067b6849fd1e866cf3007e3d37a941d8f468ddbc766af62613881ce7c4778a",
        "tests/prefill.hip": "94283c008e501e62a5d4f5f78a3986570ef2801eae01e2f59cdce8a8d9c8a0c5",
    }
    for name, expected in feature_pins.items():
        source = cmake.parent / name
        r.add(source.is_file() and hashlib.sha256(source.read_bytes()).hexdigest() == expected,
              f"grouped-moe: {name} differs from its reviewed source pin; re-audit before updating it")


def check_qwen4_routed_abi_pin(root: Path, report: Report) -> None:
    r = report.result("build_backend_contract")
    cmake = root / "features/qwen4-sm75-routed/CMakeLists.txt"
    pins = dict(re.findall(r'"([^";]+);([a-f0-9]{64})"', read_text(cmake))) if cmake.is_file() else {}
    required = {"include/strata/kernels/iq_kernels.hpp", "src/kernels/cuda/iq_kernels.cu"}
    r.add(set(pins) == required, "qwen4-sm75-routed must pin the layout declaration and routed CUDA launcher")
    for name in sorted(required & pins.keys()):
        source = root / "third_party/upstream/engine" / name
        r.add(source.is_file() and hashlib.sha256(source.read_bytes()).hexdigest() == pins[name],
              f"qwen4-sm75-routed: upstream {name} changed; re-audit the routed launch ABI")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent,
                        help="repository root (default: parent of tools/)")
    parser.add_argument("--expected-cuda-arch", default="86",
                        help="expected CUDA architecture when checking a CUDA build (default: 86)")
    parser.add_argument("--build-dir", type=Path, help="configured build directory to verify")
    parser.add_argument("--allow-legacy-patches", action="store_true",
                        help="allow patches/ to exist during the migration")
    args = parser.parse_args()
    root = args.root.resolve()
    report = Report()
    cache = args.build_dir / "CMakeCache.txt" if args.build_dir else None
    entries = dict(re.findall(r"^([^/#:=]+):[^=]+=(.*)$", read_text(cache), re.M)) if cache and cache.is_file() else {}
    sm75_qwen4 = (entries.get("STRATA_ENABLE_CUDA") == "ON" and
                  entries.get("STRATA_ENABLE_HIP") == "OFF" and
                  entries.get("CMAKE_CUDA_ARCHITECTURES") == "75" and
                  entries.get("STRATA_GEOMETRY") == "q4_lite" and
                  entries.get("STRATA_BUILD_POLY") == "OFF" and
                  entries.get("HERD_FEATURES") in {"none", "qwen4-sm75-routed"})
    if sm75_qwen4:
        check_qwen4_routed_abi_pin(root, report)

    check_cmake_balance(root, report)
    check_cmake_file_refs(root, report)
    check_no_legacy_patches(root, report, args.allow_legacy_patches)
    check_single_constructor(root, report)
    check_elf_fences(root, report)
    features, modules = check_manifest_and_dag(root, report, not sm75_qwen4)
    check_default_enabled_sync(root, report, features, modules)
    check_cet_flag_discipline(root, report)
    check_no_autoload_single_owner(root, report)
    check_dependency_direction(root, report)
    check_cxx(root, report)
    check_cxx_werror_and_hygiene(root, report)
    check_selector_model(root, report, features)
    check_attach_target_type_discipline(root, report)
    check_elf_retain_and_failclosed_fence(root, report)
    check_config_export_gate_parity(root, report)
    check_standalone_upstream_paths(root, report)
    check_cpp_diamond_fixture(root, report)
    check_batch_copy_draft_abi_pin(root, report, not sm75_qwen4)
    check_grouped_moe_abi_pin(root, report, not sm75_qwen4)
    if args.build_dir:
        result = report.result("build_backend_contract")
        if not cache.is_file():
            result.add(False, f"missing CMake cache: {cache}")
        else:
            if entries.get("STRATA_ENABLE_CUDA") == "ON":
                result.add(entries.get("STRATA_ENABLE_HIP") == "OFF", "CUDA and HIP must not both be enabled")
                result.add(entries.get("CMAKE_CUDA_ARCHITECTURES") == args.expected_cuda_arch,
                           f"CUDA architecture must be {args.expected_cuda_arch}, got {entries.get('CMAKE_CUDA_ARCHITECTURES', '(missing)')}")
                commands = args.build_dir / "compile_commands.json"
                if commands.is_file():
                    wanted = {"src/kernels/cuda/native_mmvq.cu": "grouped-moe",
                              "src/poly/inkling2.cu": "turboquant-kv",
                              "src/kernels/cuda/iq_kernels.cu": "qwen4-sm75-routed"}
                    enabled = set(entries.get("HERD_FEATURES", "").split(","))
                    padded = set()
                    for command in json.loads(read_text(commands)):
                        source = command.get("file", "")
                        tokens = command.get("arguments") or shlex.split(command.get("command", ""))
                        host_flags = {flag for t in tokens if t.startswith("-Xcompiler=")
                                      for flag in t.split("=", 1)[1].split(",")}
                        if {"-fno-inline", "-fpatchable-function-entry=16"} <= host_flags:
                            padded.update(tu for tu in wanted if source.endswith("/" + tu))
                        if "/features/" in source and source.endswith(".hip"):
                            cuda_compile = (any(Path(arg).name == "nvcc" for arg in tokens) and
                                            any(tokens[i:i + 2] == ["-x", "cu"] for i in range(len(tokens) - 1)))
                            result.add(cuda_compile,
                                       f"HIP feature source not compiled as CUDA: {source}")
                    for tu, feature in wanted.items():
                        if feature in enabled:
                            result.add(tu in padded, f"{feature}: missing CUDA host patch flag for {tu}")
                else:
                    result.add(False, f"missing compile database: {commands}")
    return report.emit()


if __name__ == "__main__":
    sys.exit(main())
