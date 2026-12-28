#!/usr/bin/env python3
"""Wave X99: adversarial static contracts for fail-closed env parsers.

X99 bans driver patches / vtable hooks; whatever remains of the CDM overlap
runtime must still obey AGENTS SS1.2: unknown env values fail closed with
fprintf + std::abort, never silent OFF.  And HERD_MUSA_MTP_TOP2_TREE must not
carry two conflicting legality sets (header 0|1 vs seams 0|1|2) where the
abort-or-not outcome depends on which static initializer runs first.

Contracts (all statically verifiable against the real parser bodies):
- C1: HERD_MUSA_CDM_OVERLAP in musa_sym_pp.hip fails closed on unknown values
      (fprintf + std::abort), not `return v && std::strcmp(v, "1") == 0;`.
- C2: HERD_MUSA_CDM_OVERLAP_LOG likewise fails closed.
- C3: HERD_MUSA_MTP_TOP2_TREE legality sets agree across imma_mtp_top2_tree.hpp
      and seams.cpp: exactly {unset, "", "0", "1", "2"} survive; anything else
      aborts in both parsers.  (Enable *semantics* may differ: header "2" maps
      to enabled/mode 2, but it must be legal everywhere.)
- C4: defaults (unset / "" / "0") are OFF in every parser above.

Read-source-only test, mirroring the musa_*_test.py convention in this dir.
"""

from __future__ import annotations

import pathlib
import re
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
SYM_PP = SRC / "musa_sym_pp.hip"
TOP2_HDR = SRC / "imma_mtp_top2_tree.hpp"
SEAMS = SRC / "seams.cpp"


def _extract_body(text: str, start_pat: str, what: str) -> str:
    """Return the brace-balanced body starting at the first match of start_pat."""
    m = re.search(start_pat, text)
    if m is None:
        raise AssertionError(f"cannot locate {what}")
    brace = text.index("{", m.start())
    depth = 0
    for i in range(brace, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[brace : i + 1]
    raise AssertionError(f"unbalanced braces in {what}")


def _extract_function_definition(text: str, name: str, where: str) -> str:
    """Extract a same-file helper definition body, e.g. parse_...(const char*)."""
    pattern = re.compile(
        r"\b" + re.escape(name) + r"\s*\([^)]*\)\s*(?:noexcept\s*)?\{"
    )
    for m in pattern.finditer(text):
        brace = text.index("{", m.start())
        depth = 0
        for i in range(brace, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    return text[m.start() : i + 1]
    raise AssertionError(f"no definition of parser helper {name}() in {where}")


def _env_parser_bodies(text: str, env_name: str, where: str) -> list[str]:
    """Parser bodies for `env_name`: direct getenv lambdas or shared helpers."""
    bodies: list[str] = []
    calls = re.finditer(
        r"(?:std::)?([A-Za-z_]\w*)\(\s*\"" + re.escape(env_name) + r"\"\s*\)", text
    )
    for m in calls:
        callee = m.group(1)
        if callee != "getenv":
            bodies.append(_extract_function_definition(text, callee, where))
            continue
        # Enclosing function body: nearest preceding top-level '{' block start.
        # We instead take a window around the getenv that must contain the
        # full parse-and-decide logic: up to the end of its lambda/statement
        # block.  Using the enclosing brace-balanced lambda init expression.
        start = text.rfind("[]", 0, m.start())
        if start == -1:
            start = max(0, m.start() - 200)
        brace = text.index("{", start)
        depth = 0
        for i in range(brace, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    bodies.append(text[start : i + 1])
                    break
        else:  # pragma: no cover
            raise AssertionError(f"unbalanced parser for {env_name} in {where}")
    if not bodies:
        raise AssertionError(f"no parser call for \"{env_name}\" found in {where}")
    return bodies


def _accepts_literal(body: str, lit: str) -> bool:
    """True if body explicitly accepts exact env string `lit` (single char)."""
    c = re.escape(lit)
    return bool(
        re.search(rf"""\[0\]\s*==\s*'{c}'""", body)
        or re.search(rf'std::strcmp\([^)]*,\s*"{c}"\)\s*==\s*0', body)
        or re.search(rf'std::strcmp\([^)]*,\s*"{c}"\)\s*!=\s*0', body)
        or re.search(rf'v\s*==\s*"{c}"', body)
    )


def _fails_closed(body: str) -> bool:
    return "std::abort" in body and ("std::fprintf" in body or "fprintf" in body)


class MusaX99ParserFailclosedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        for p in (SYM_PP, TOP2_HDR, SEAMS):
            if not p.is_file():
                raise AssertionError(f"Missing source: {p}")
        cls.sym_pp = SYM_PP.read_text(encoding="utf-8")
        cls.top2 = TOP2_HDR.read_text(encoding="utf-8")
        cls.seams = SEAMS.read_text(encoding="utf-8")

    # ---- C1/C2: CDM overlap parsers must fail closed ----------------------

    def _check_cdm_parser(self, env_name: str) -> None:
        bodies = _env_parser_bodies(self.sym_pp, env_name, "musa_sym_pp.hip")
        for body in bodies:
            self.assertTrue(
                _fails_closed(body),
                f"{env_name} parser must fprintf + std::abort on unknown "
                f"values (fail-closed), got body:\n{body}",
            )
            self.assertNotRegex(
                body,
                r'return\s+v\s*&&\s*std::strcmp\(\s*v,\s*"1"\s*\)\s*==\s*0\s*;',
                f"{env_name} still uses silent strcmp==\"1\" (any non-\"1\" "
                "value, e.g. a typo like \"2\"/\"yes\", silently means OFF)",
            )
            # C4: default OFF -- unset/empty/"0" accepted and maps to false.
            self.assertTrue(
                _accepts_literal(body, "0"),
                f"{env_name} parser must explicitly accept \"0\" (default OFF)",
            )
            self.assertTrue(
                _accepts_literal(body, "1"),
                f"{env_name} parser must explicitly accept \"1\"",
            )

    def test_cdm_overlap_fails_closed(self) -> None:
        self._check_cdm_parser("HERD_MUSA_CDM_OVERLAP")

    def test_cdm_overlap_log_fails_closed(self) -> None:
        self._check_cdm_parser("HERD_MUSA_CDM_OVERLAP_LOG")

    # ---- C3/C4: TOP2_TREE legality set must agree (0|1|2) -----------------

    def _top2_body(self, text: str, fn_pat: str, where: str) -> str:
        bodies = _env_parser_bodies(text, "HERD_MUSA_MTP_TOP2_TREE", where)
        joint = "\n".join(bodies)
        self.assertTrue(
            _fails_closed(joint),
            f"{where} TOP2_TREE parser must fprintf + std::abort on illegal values",
        )
        return joint

    def test_top2_tree_legality_set_is_012_in_both_parsers(self) -> None:
        cases = (
            ("imma_mtp_top2_tree.hpp", self.top2),
            ("seams.cpp", self.seams),
        )
        for where, text in cases:
            body = self._top2_body(text, r"HERD_MUSA_MTP_TOP2_TREE", where)
            for lit in ("0", "1", "2"):
                self.assertTrue(
                    _accepts_literal(body, lit),
                    f'{where}: HERD_MUSA_MTP_TOP2_TREE="{lit}" must be legal '
                    "(must not abort); the two parsers must share one legality set",
                )
            # C4: unset/empty handled before any abort.
            self.assertRegex(
                body,
                r"!\s*v\b|!\s*\*\s*v\b|v\[0\]\s*==\s*'\\0'",
                f"{where}: unset/empty TOP2_TREE must default to OFF, not abort",
            )

    def test_top2_tree_header_does_not_reject_2(self) -> None:
        # Adversarial regression case for the known X96 trap: with "=2" the
        # header parser (0|1 only) would abort whenever its static initializer
        # happened to run, while seams.cpp (0|1|2) accepts Top-3 (R=4).
        body = self._top2_body(self.top2, r"HERD_MUSA_MTP_TOP2_TREE", "header")
        self.assertTrue(
            _accepts_literal(body, "2"),
            'imma_mtp_top2_tree.hpp still rejects HERD_MUSA_MTP_TOP2_TREE="2"; '
            "enabling semantics may treat 2 as enabled, but it must be legal",
        )


if __name__ == "__main__":
    unittest.main()
