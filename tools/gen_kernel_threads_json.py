#!/usr/bin/env python3
"""扫描源码发射点，生成 kernel 名 -> block 线程数的侧车 JSON。

输出对象形态: {"<kernel name>": <threads int>, ...}，键排序，只供
tools/elf_note_audit.py --threads-json 消费。本工具只做文本扫描。

发射形态只认三类且 block 须静态定值:
  (1) kernel<<<grid, N[, ...]>]]，第二参为整数内字面量(允许 u/U 后缀);
  (2) 第二参为单参 dim3(N) 字面量;
  (3) 第二参为(全限定)整数常量标识符，且其定义在扫描文件集中唯一可定
      (同名多定义须同值):constexpr int NAME = N(允许同行多声明
      constexpr int A = n, B = N, ...，逐声明独立解析，非字面量声明不认)
/ #define NAME N(单行字面)。
变量/表达式/未定义或多义常量一律跳过计数(skipped_nonliteral)，不猜。
整数值不在 {32,64,128,256,512,1024} 内的发射同样先逐条跳过并计入
skipped_nonliteral，理由写 stderr(invalid_threads 行);不参与键分组。
在可分组值内，唯一值不在消费者值域 {128,256,512} 的输出键不写入
JSON，改计入 skipped_out_of_range(按被拒互异键计)，具名写 stderr
(out_of_range_threads 行);歧义键保持 skipped_ambiguous 语义不变。

核名键两类:
  (a) 发射设计符原文归一化(去全部空白，含模板实参，如 foo_kernel<true,2>);
  (b) 基名(去模板实参，:: 前缀只保留末段)。(a) 仅其值唯一时写入;
      (b) 仅当该基名全部字面发射的 block 值唯一时写入。与 (a) 同名时
      以 (a) 为准。冲突键不写并计入 skipped_ambiguous(按被拒的互异键计，
      非按发射次数)，具名写 stderr。

计数口径:
  scanned_launches   扫描到的 <<<...>>> 发射总数(含跳过项);
  skipped_nonliteral block 非静态可定或值不被允许的发射次数;
  skipped_ambiguous 因值冲突被拒的 output 键个数((a)+(b) 合计);
  skipped_out_of_range 唯一值在 {32,64,1024} 被拒的 output 键个数;
  emitted_keys       最终 JSON 键数。

输出分流: 缺省 stdout 只出 JSON，明细与汇总尾行写 stderr;带 --out 时
JSON 写文件，汇总尾行同时出 stdout 与 stderr 尾行。根目录缺失即
fail-closed: 具名 stderr + 退出码 2，绝不静默输出空表。
"""

import argparse
import json
import os
import re
import sys

ALLOWED_THREADS = {32, 64, 128, 256, 512, 1024}
# CANONICAL OF CONSUMER VALUE DOMAIN: elf_note_audit.VGPR_CLIFF_BY_THREADS
# key set. Keys whose unique value is outside this set must not reach the
# JSON or the consumer rejects the whole sidecar fail-closed (exit 2).
EMIT_THREADS = {128, 256, 512}
EXTENSIONS = {".hip", ".cu", ".cpp", ".cuh", ".hpp", ".h"}
DEFAULT_ROOTS = [
    "features/grouped-moe/src",
    "features/turboquant-kv/src",
    "features/leapquant-v3/src",
]

_LITERAL = r"(?:0[xX][0-9a-fA-F]+|[0-9]+)[uU]?"
_LITERAL_RE = re.compile(r"((?:0[xX][0-9a-fA-F]+)|(?:[0-9]+))[uU]?")
_DIM3_RE = re.compile(r"dim3\s*\(\s*(" + _LITERAL + r")\s*\)")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*")
_MACRO_RE = re.compile(
    r"(?m)^[ \t]*#[ \t]*define[ \t]+([A-Za-z_][A-Za-z0-9_]*)[ \t]+("
    + _LITERAL
    + r")[ \t]*$"
)
_CONSTEXPR_RE = re.compile(
    r"\b(?:static\s+|inline\s+)*constexpr\s+(?:static\s+|inline\s+)*int\s+"
    r"((?:[A-Za-z_][A-Za-z0-9_]*::)*[A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^;]+);"
)
_CONSTEXPR_DECL_RE = re.compile(
    r"\s*((?:[A-Za-z_][A-Za-z0-9_]*::)*[A-Za-z_][A-Za-z0-9_]*)\s*=\s*("
    + _LITERAL
    + r")\s*"
)


def _parse_literal(token):
    m = _LITERAL_RE.fullmatch(token.strip())
    if m is None:
        return None
    text = m.group(1)
    if text[:2].lower() == "0x":
        return int(text, 16)
    return int(text, 10)


def _blank_comments_and_strings(text):
    """把注释与字符串/字符字面量内容抹成空格(保留换行与长度)。"""
    out = []
    i = 0
    n = len(text)
    prev = " "
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if c == "/" and nxt == "*":
            out.append(" ")
            out.append(" ")
            i += 2
            while i < n and not (text[i] == "*" and i + 1 < n and text[i + 1] == "/"):
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
            if i < n:
                out.append(" ")
                out.append(" ")
                i += 2
            continue
        if c == '"' or (c == "'" and not (prev.isalnum() or prev in ("_", "."))):
            quote = c
            out.append(" ")
            i += 1
            while i < n and text[i] != "\n":
                if text[i] == "\\" and i + 1 < n and text[i + 1] != "\n":
                    out.append(" ")
                    out.append(" ")
                    i += 2
                    continue
                ch = text[i]
                out.append(" ")
                i += 1
                if ch == quote:
                    break
            continue
        out.append(c)
        if not c.isspace():
            prev = c
        i += 1
    return "".join(out)


def _split_args(inner):
    args = []
    cur = []
    depth_paren = depth_bracket = depth_brace = 0
    for ch in inner:
        if ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren -= 1
        elif ch == "[":
            depth_bracket += 1
        elif ch == "]":
            depth_bracket -= 1
        elif ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace -= 1
        if ch == "," and depth_paren == 0 and depth_bracket == 0 and depth_brace == 0:
            args.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    args.append("".join(cur))
    return args


def _skip_ws_back(text, j):
    while j > 0 and text[j - 1].isspace():
        j -= 1
    return j


def _ident_start_back(text, j):
    while j > 0 and (text[j - 1].isalnum() or text[j - 1] == "_"):
        j -= 1
    return j


def _extract_designator(text, launch_start):
    """向后解析 <<< 之前的设计符(ns::foo<args> / foo)，返回原文或 None。"""
    j = _skip_ws_back(text, launch_start)
    if j == 0:
        return None
    parts = []
    while j > 0:
        if text[j - 1] == ">":
            depth = 0
            k = j - 1
            while k >= 0:
                if text[k] == ">":
                    depth += 1
                elif text[k] == "<":
                    depth -= 1
                    if depth == 0:
                        break
                k -= 1
            if k < 0:
                return None
            atom_start = k
            m = _skip_ws_back(text, atom_start)
            ident = _ident_start_back(text, m)
            if ident < m:
                atom_start = ident
        elif text[j - 1].isalnum() or text[j - 1] == "_":
            atom_start = _ident_start_back(text, j)
            if atom_start == j:
                return None
        else:
            break
        parts.append(text[atom_start:j])
        j = _skip_ws_back(text, atom_start)
        if j >= 2 and text[j - 2:j] == "::":
            j = _skip_ws_back(text, j - 2)
            continue
        break
    if not parts:
        return None
    return "::".join(reversed(parts))


def _base_name(normalized):
    kept = []
    depth = 0
    for ch in normalized:
        if ch == "<":
            depth += 1
            continue
        if ch == ">":
            depth = max(0, depth - 1)
            continue
        if depth == 0:
            kept.append(ch)
    last = "".join(kept).split("::")[-1]
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", last):
        return last
    return None


def _collect_constants(texts, full_map, simple_map):
    def record(name, token):
        value = _parse_literal(token)
        if value is None:
            return
        full_map.setdefault(name, set()).add(value)
        simple_map.setdefault(name.split("::")[-1], set()).add(value)

    for text in texts:
        for m in _MACRO_RE.finditer(text):
            record(m.group(1), m.group(2))
        for m in _CONSTEXPR_RE.finditer(text):
            # 同行多声明 constexpr int A = n, B = N; 括号深度切分后逐声明
            # 独立解析:仅当该声明初始化项整段为字面量才记录(不做表达式求值)。
            decl_text = m.group(1) + "=" + m.group(2)
            for part in _split_args(decl_text):
                dm = _CONSTEXPR_DECL_RE.fullmatch(part)
                if dm is not None:
                    record(re.sub(r"\s+", "", dm.group(1)), dm.group(2))


def _resolve_block(arg, full_map, simple_map):
    text = arg.strip()
    value = _parse_literal(text)
    if value is not None:
        return value
    m = _DIM3_RE.fullmatch(text)
    if m is not None:
        return _parse_literal(m.group(1))
    compact = re.sub(r"\s+", "", text)
    if _IDENT_RE.fullmatch(compact):
        values = full_map.get(compact)
        if values is None:
            values = simple_map.get(compact.split("::")[-1])
        if values is not None and len(values) == 1:
            return next(iter(values))
    return None


def _scan(roots):
    files = []
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            for name in sorted(filenames):
                if os.path.splitext(name)[1].lower() in EXTENSIONS:
                    files.append(os.path.join(dirpath, name))
    files.sort()

    texts = []
    for path in files:
        with open(path, encoding="utf-8", errors="replace") as fh:
            texts.append(_blank_comments_and_strings(fh.read()))

    consts_full = {}
    consts_simple = {}
    _collect_constants(texts, consts_full, consts_simple)

    scanned = 0
    skipped_nonliteral = 0
    invalid = {}  # (designator, value) -> count
    full_values = {}  # (a) 键 -> set(values)
    base_values = {}  # (b) 基名 -> set(values)

    for text in texts:
        idx = 0
        while True:
            start = text.find("<<<", idx)
            if start < 0:
                break
            end = text.find(">>>", start + 3)
            scanned += 1
            if end < 0:
                skipped_nonliteral += 1
                break
            args = _split_args(text[start + 3:end])
            raw = _extract_designator(text, start)
            value = None
            if raw is not None and len(args) >= 2:
                value = _resolve_block(args[1], consts_full, consts_simple)
            if raw is None or value is None:
                skipped_nonliteral += 1
            elif value not in ALLOWED_THREADS:
                skipped_nonliteral += 1
                key = re.sub(r"\s+", "", raw)
                invalid[(key, value)] = invalid.get((key, value), 0) + 1
            else:
                normalized = re.sub(r"\s+", "", raw)
                full_values.setdefault(normalized, set()).add(value)
                base = _base_name(normalized)
                if base is not None:
                    base_values.setdefault(base, set()).add(value)
            idx = end + 3

    output = {}
    ambiguous_lines = []
    out_of_range_lines = []
    skipped_ambiguous = 0
    skipped_out_of_range_keys = set()

    def _emit_or_reject(key, value):
        # (a) 与 (b) 同名同值时 (b) 不重复计数;域外拒绝按互异键计一次。
        if value in EMIT_THREADS:
            output[key] = value
        elif key not in skipped_out_of_range_keys:
            skipped_out_of_range_keys.add(key)
            out_of_range_lines.append(
                "out_of_range_threads {} value={}".format(key, value))

    for key in sorted(full_values):
        values = full_values[key]
        if len(values) == 1:
            _emit_or_reject(key, next(iter(values)))
        else:
            skipped_ambiguous += 1
            ambiguous_lines.append(
                "ambiguous_a {} values={}".format(key, ",".join(str(v) for v in sorted(values)))
            )
    for key in sorted(base_values):
        if key in output or key in skipped_out_of_range_keys:
            continue
        values = base_values[key]
        if len(values) == 1:
            _emit_or_reject(key, next(iter(values)))
        else:
            skipped_ambiguous += 1
            ambiguous_lines.append(
                "ambiguous_base {} values={}".format(
                    key, ",".join(str(v) for v in sorted(values))
                )
            )

    invalid_lines = [
        "invalid_threads {} value={} count={}".format(key, value, invalid[(key, value)])
        for (key, value) in sorted(invalid)
    ]
    return {
        "output": output,
        "scanned": scanned,
        "skipped_nonliteral": skipped_nonliteral,
        "skipped_ambiguous": skipped_ambiguous,
        "skipped_out_of_range": len(skipped_out_of_range_keys),
        "detail_lines": invalid_lines + ambiguous_lines + out_of_range_lines,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="扫描发射点生成 kernel threads 侧车 JSON"
    )
    parser.add_argument("--roots", nargs="+", default=None,
                        help="源码根目录(可多个);缺省用 DEFAULT_ROOTS")
    parser.add_argument("--out", default=None, help="输出路径;缺省写 stdout")
    ns = parser.parse_args(argv)

    roots = []
    for root in ns.roots if ns.roots is not None else DEFAULT_ROOTS:
        if root not in roots:
            roots.append(root)

    missing = False
    for root in roots:
        if not os.path.exists(root):
            print("error: root not found: {}".format(root), file=sys.stderr)
            missing = True
        elif not os.path.isdir(root):
            print("error: root is not a directory: {}".format(root), file=sys.stderr)
            missing = True
    if missing:
        return 2

    result = _scan(roots)
    output = result["output"]
    summary = (
        "scanned_launches={} skipped_nonliteral={} "
        "skipped_ambiguous={} skipped_out_of_range={} emitted_keys={}".format(
            result["scanned"],
            result["skipped_nonliteral"],
            result["skipped_ambiguous"],
            result["skipped_out_of_range"],
            len(output),
        )
    )
    payload = json.dumps(output, sort_keys=True, indent=2) + "\n"

    if ns.out is not None:
        try:
            with open(ns.out, "w", encoding="utf-8") as fh:
                fh.write(payload)
        except OSError as exc:
            print("error: cannot write --out {}: {}".format(ns.out, exc), file=sys.stderr)
            return 2
        print(summary)
    else:
        sys.stdout.write(payload)

    for line in result["detail_lines"]:
        print(line, file=sys.stderr)
    print(summary, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
