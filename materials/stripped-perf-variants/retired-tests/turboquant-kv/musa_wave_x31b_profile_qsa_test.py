#!/usr/bin/env python3
"""Wave X31-B adversarial QA suite: uncaptured `HERD_MUSA_PROFILE_QSA=1` breakdown
in `q4rows` (`features/turboquant-kv/src/seams_cuda.cpp`).

Ordered Requirements (N=9, preserving precedence & sequence):
  R1_STATIC_Q4ROWS_PROFILE_CONTRACT:
      - `HERD_MUSA_PROFILE_QSA` is read via `std::getenv("HERD_MUSA_PROFILE_QSA")`;
      - strict `"1"` enables, default OFF (rejects unset / "" / "0" / malformed);
      - `cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
        cap == cudaStreamCaptureStatusNone` guard appears strictly BEFORE the
        first `cudaEventCreate`;
      - bounded static counter guard (limit in [1, 64]) + increment;
      - RAII struct defines `cudaEvent_t ev[5]`, `bool active`, and a destructor
        that calls `cudaEventDestroy`;
      - 4 segment marks (`lin`, `prep`, `attend`, `wo`) + `tot`, with ordering
        `mark(0) < lin_mixed < mark(1) < q4_fp16_kv_active < prep < mark(2) <
         attend < mark(3) < wo < mark(4) < finish`;
      - prints `[herd-prof-qsa]` line containing `tot=`, `lin=`, `prep=`,
        `attend=`, `wo=`; 5 `cudaEventElapsedTime` calls; sync + record present.
  R2_ENV_UNSET_ZERO_OFF:
      env unset / "" / "0" / malformed values -> create=0, destroy=0, record=0,
      sync=0, print=0.
  R3_CAPTURE_ACTIVE_ZERO_EVENTS:
      env="1" while `cudaStreamIsCapturing` reports Active -> create=0, sync=0,
      destroy=0, print=0 (0 event creation / 0 sync during graph capture).
  R4_CAPTURED_FULL_SEGMENT_PROFILE:
      env="1", uncaptured, fp16 path -> create=5, record=5, sync=1,
      elapsed=5, destroy=5 (0 leak after scope), exactly 1 `[herd-prof-qsa]`
      line with exact pair mapping (lin=e0-e1, prep=e1-e2, attend=e2-e3,
      wo=e3-e4, tot=e0-e4), correct sparse/ph128 flags.
  R5_NON_FP16_EARLY_RETURN_NO_LEAK:
      env="1", uncaptured, fp16 path inactive (early return after mark(1)) ->
      created events are all destroyed by RAII (create==destroy, active_left=0,
      sync=0, print=0).
  R6_ROWS_LT2_GUARD:
      env="1", uncaptured, rows=1 -> create=0, destroy=0, print=0.
  R7_DOUBLE_FINISH_IDEMPOTENT:
      calling finish() twice prints only one line and syncs once.
  R8_PARTIAL_CREATE_FAILURE_NO_LEAK:
      cudaEventCreate failing mid-way destroys already-created events; no
      destructor double-destroy; no record/sync/print.
  R9_COUNTER_LIMIT_25:
      27 consecutive init/finish cycles create at most 25*5=125 events
      (26th/27th create=0), destroy=125, sync=25, 25 printed lines.

Algorithm G Axes:
  - Axis A (env): {UNSET, "", "0", "1", "2", "10", "01", "true", " 1", "1 "}
  - Axis B (capture): {None, Active}
  - Axis C (path): {full(fp16ok), full_sparse, nofp16(mark0..1 only), rows1,
                   double_finish, fail_create(1/2), counter_limit(27 cycles)}
  - Axis D (mock outcome): {create, destroy, active_left, record, sync, elapsed,
                            pairs, printed line count/content}

Meta-QA:
  - Clean live repo passes all strict audits;
  - >=20 static scalpel mutants + 6 behavioral mutants killed.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
SEAMS_CUDA = REPO_ROOT / "features/turboquant-kv/src/seams_cuda.cpp"

ENV_NAME = "HERD_MUSA_PROFILE_QSA"
MARKER = "[herd-prof-qsa]"


# ---------------------------------------------------------------------------
# Lexical helpers
# ---------------------------------------------------------------------------

def strip_cpp_comments(src: str) -> str:
    """Remove // and /* */ comments while preserving string/char literals."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = src[i]
                out.append(c)
                i += 1
                if c == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif c == quote:
                    break
        elif ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def find_matching_brace(src: str, open_idx: int) -> int:
    if open_idx < 0 or open_idx >= len(src) or src[open_idx] != "{":
        return -1
    depth = 0
    i = open_idx
    n = len(src)
    in_str: Optional[str] = None
    while i < n:
        c = src[i]
        if in_str is not None:
            if c == "\\":
                i += 2
                continue
            if c == in_str:
                in_str = None
        else:
            if c in ('"', "'"):
                in_str = c
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    return -1


def extract_q4rows(src_stripped: str) -> Optional[str]:
    m = re.search(r"\bvoid\s+q4rows\s*\(", src_stripped)
    if not m:
        return None
    brace = src_stripped.find("{", m.end())
    if brace < 0:
        return None
    end = find_matching_brace(src_stripped, brace)
    if end < 0:
        return None
    return src_stripped[m.start():end + 1]


def extract_prof_struct(q4rows_body: str) -> Tuple[Optional[str], Optional[str]]:
    for m in re.finditer(r"\bstruct\s+(\w+)\s*\{", q4rows_body):
        brace = q4rows_body.find("{", m.start())
        end = find_matching_brace(q4rows_body, brace)
        if end < 0:
            continue
        text = q4rows_body[m.start():end + 1]
        if "cudaEvent_t" in text:
            return m.group(1), text
    return None, None


def _replace_once(src: str, old: str, new: str, tag: str = "") -> str:
    cnt = src.count(old)
    if cnt != 1:
        raise AssertionError(f"expected exactly 1 occurrence of {old[:80]!r} ({tag}), found {cnt}")
    return src.replace(old, new, 1)


# ---------------------------------------------------------------------------
# R1 static audit
# ---------------------------------------------------------------------------

def audit_r1(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_cpp_comments(src)
    q4rows = extract_q4rows(clean)
    if q4rows is None:
        return [("R1_Q4ROWS_MISSING", "q4rows function not found in seams_cuda.cpp")]

    sname, stext = extract_prof_struct(q4rows)
    if stext is None:
        return [("R1_PROF_STRUCT_MISSING", "no struct containing cudaEvent_t found inside q4rows")]

    # 1) env var presence + strict "1" parse
    if not re.search(r'std::getenv\s*\(\s*"HERD_MUSA_PROFILE_QSA"\s*\)|'
                     r'getenv\s*\(\s*"HERD_MUSA_PROFILE_QSA"\s*\)', q4rows):
        errs.append(("R1_PROF_ENV_VAR_MISSING", "HERD_MUSA_PROFILE_QSA getenv missing in q4rows"))

    has_one = re.search(r"\[\s*0\s*\]\s*==\s*'1'", stext) is not None
    has_nul = (re.search(r"\[\s*1\s*\]\s*==\s*'\\0'", stext) is not None
               or re.search(r"!\s*\w+\s*\[\s*1\s*\]", stext) is not None
               or re.search(r"\[\s*1\s*\]\s*==\s*0\b", stext) is not None)
    if not (has_one and has_nul):
        errs.append(("R1_PROF_ENV_STRICT_ONE_BAD",
                     "env parser must strictly accept only '1' (checks [0]=='1' and [1]=='\\0')"))

    # 2) capture guard exists and strictly precedes cudaEventCreate
    cap_idx = q4rows.find("cudaStreamIsCapturing")
    if cap_idx < 0:
        errs.append(("R1_PROF_CAPTURE_GUARD_MISSING", "cudaStreamIsCapturing guard missing"))
    if "cudaStreamCaptureStatusNone" not in q4rows or not re.search(
            r"\bcap\s*!=\s*cudaStreamCaptureStatusNone|cudaStreamCaptureStatusNone\s*!=\s*cap",
            stext):
        errs.append(("R1_PROF_CAPTURE_STATUS_MISSING",
                     "cap != cudaStreamCaptureStatusNone check missing"))
    first_create = q4rows.find("cudaEventCreate")
    if cap_idx >= 0 and first_create >= 0 and cap_idx > first_create:
        errs.append(("R1_PROF_CAPTURE_ORDER_BAD",
                     "cudaStreamIsCapturing guard must appear before cudaEventCreate"))

    # 3) event array / active flag / RAII destructor
    if not re.search(r"cudaEvent_t\s+\w+\s*\[\s*5\s*\]", stext):
        errs.append(("R1_PROF_EVENT_ARRAY_BAD", "struct must declare cudaEvent_t <name>[5]"))
    if not re.search(r"\bbool\s+active\b", stext):
        errs.append(("R1_PROF_ACTIVE_FLAG_MISSING", "struct must declare bool active"))

    dtor_ok = False
    for dm in re.finditer(r"~\s*\w+\s*\(", stext):
        brace = stext.find("{", dm.end())
        if brace < 0:
            continue
        end = find_matching_brace(stext, brace)
        if end < 0:
            continue
        dtxt = stext[dm.start():end + 1]
        if "cudaEventDestroy" in dtxt:
            dtor_ok = True
            break
    if not dtor_ok:
        errs.append(("R1_PROF_RAII_DTOR_MISSING",
                     "struct must define destructor calling cudaEventDestroy"))

    # 4) bounded counter guard + increment
    found_bound = False
    for ln in stext.splitlines():
        if "cnt" not in ln:
            continue
        for bm in re.finditer(r"(?:>=|>|<=|<)\s*(\d+)", ln):
            val = int(bm.group(1))
            if 1 <= val <= 64:
                found_bound = True
    if not found_bound:
        errs.append(("R1_PROF_COUNTER_LIMIT_BAD",
                     "bounded counter guard with threshold in [1,64] required"))
    if not (re.search(r"\+\+\s*\w*cnt\w*", stext) or re.search(r"\w*cnt\w*\s*(?:\+\+|\+=)", stext)):
        errs.append(("R1_PROF_COUNTER_INCREMENT_MISSING",
                     "profiling counter must be incremented on successful init"))

    # 5) marker + fields on the marker line
    marker_lines = [ln for ln in q4rows.splitlines() if MARKER in ln]
    if not marker_lines:
        errs.append(("R1_PROF_MARKER_MISSING", f"{MARKER} output missing in q4rows"))
    else:
        mline = marker_lines[0]
        missing_fields = [tok for tok in ("tot=", "lin=", "prep=", "attend=", "wo=")
                          if tok not in mline]
        if missing_fields:
            errs.append(("R1_PROF_FIELDS_BAD",
                         f"{MARKER} line missing field(s): {missing_fields}"))

    # 6) event API calls
    if ("cudaEventCreate" not in stext or "cudaEventRecord" not in stext
            or "cudaEventSynchronize" not in stext
            or "cudaEventDestroy" not in stext):
        errs.append(("R1_PROF_EVENT_API_MISSING",
                     "struct must use Create/Record/Synchronize/Destroy event APIs"))
    if len(re.findall(r"cudaEventElapsedTime\s*\(", q4rows)) < 5:
        errs.append(("R1_PROF_EVENT_API_MISSING",
                     "must have >=5 cudaEventElapsedTime calls (4 segments + tot)"))

    # 7) mark ordering across q4rows
    marks: Dict[int, int] = {}
    for k in range(5):
        mm = re.search(rf"\.\s*mark\s*\(\s*{k}\s*\)", q4rows)
        if mm:
            marks[k] = mm.start()
    init_m = re.search(r"\.\s*init\s*\(", q4rows)
    finish_m = re.search(r"\.\s*finish\s*\(", q4rows)
    lin_calls = [m.start() for m in re.finditer(r"lin_mixed\s*\(", q4rows)]
    q4fp16_pos = q4rows.find("q4_fp16_kv_active")
    prep_pos = q4rows.find("q4_prep_fp16_rows_host_musa")
    attend_pos = q4rows.find("attend_fp16_seqs_musa")
    wo_pos = q4rows.find("e->lin(b.wo")
    order_bad = False
    if not all(k in marks for k in range(5)) or init_m is None or finish_m is None:
        order_bad = True
    else:
        if not (init_m.start() < marks[0]):
            order_bad = True
        if not lin_calls or not (marks[0] < lin_calls[0]):
            order_bad = True
        if not (marks[1] > lin_calls[-1] and q4fp16_pos >= 0 and marks[1] < q4fp16_pos):
            order_bad = True
        if not (prep_pos >= 0 and attend_pos >= 0 and prep_pos < marks[2] < attend_pos):
            order_bad = True
        if not (attend_pos >= 0 and wo_pos >= 0 and attend_pos < marks[3] < wo_pos):
            order_bad = True
        wo_else_pos = q4rows.find("q4project_out", marks[3]) if 3 in marks else -1
        if not (wo_pos < marks[4] and (wo_else_pos < 0 or marks[4] > wo_else_pos)):
            order_bad = True
        if not (marks[4] < finish_m.start()):
            order_bad = True
        if q4fp16_pos >= 0 and not (q4fp16_pos < marks[2]):
            order_bad = True
        if q4fp16_pos >= 0:
            b_open = q4rows.find("{", q4fp16_pos)
            b_end = find_matching_brace(q4rows, b_open) if b_open >= 0 else -1
            for _nm, _ppos in (("mark2", marks.get(2)), ("mark3", marks.get(3)),
                               ("mark4", marks.get(4)),
                               ("finish", finish_m.start() if finish_m else None)):
                if _ppos is None or b_open < 0 or b_end < 0 or not (b_open < _ppos < b_end):
                    order_bad = True
    if order_bad:
        errs.append(("R1_PROF_MARK_ORDER_BAD",
                     "mark(0..4)/init/finish ordering around lin_mixed/prep/attend/wo violated"))
    if init_m is None:
        errs.append(("R1_PROF_INIT_ORDER_BAD", "profiler init() call missing"))
    elif 0 in marks and init_m.start() >= marks[0]:
        errs.append(("R1_PROF_INIT_ORDER_BAD", "init() must be called before mark(0)"))
    if finish_m is None:
        errs.append(("R1_PROF_MARK_ORDER_BAD", "finish() call missing"))

    return errs


# ---------------------------------------------------------------------------
# R2 C++20 behavioral + RAII leak-detection harness
# ---------------------------------------------------------------------------

CPP_PRELUDE = r'''
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstddef>

using cudaStream_t = void*;
struct MockEvent;
using cudaEvent_t = MockEvent*;
enum cudaStreamCaptureStatus {
    cudaStreamCaptureStatusNone = 0,
    cudaStreamCaptureStatusActive = 1,
    cudaStreamCaptureStatusInvalidated = 2
};
static const int cudaSuccess = 0;

struct MockEvent { int id; };
static MockEvent g_pool[1024];
static int g_pool_next_id = 0;
static int g_create_calls = 0, g_create_ok = 0;
static int g_destroy_calls = 0, g_destroy_ok = 0, g_destroy_null = 0, g_destroy_bad = 0;
static int g_active_events = 0;
static int g_record_calls = 0, g_record_bad = 0;
static int g_sync_calls = 0, g_sync_bad = 0;
static int g_elapsed_calls = 0, g_elapsed_bad = 0;
static int g_capture_calls = 0, g_capturing_status = 0;
static int g_fail_create_at = -1;
static int g_pair_a[256], g_pair_b[256], g_pair_n = 0;

static bool is_live_event(cudaEvent_t ev, int* out_id) {
    if (!ev) return false;
    for (int i = 0; i < 1024; ++i) {
        if (&g_pool[i] == ev) {
            if (g_pool[i].id > 0) {
                if (out_id) *out_id = g_pool[i].id;
                return true;
            }
            return false;
        }
    }
    return false;
}

static int cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* st) {
    ++g_capture_calls;
    if (st) *st = static_cast<cudaStreamCaptureStatus>(g_capturing_status);
    return cudaSuccess;
}

static int cudaEventCreate(cudaEvent_t* ev) {
    ++g_create_calls;
    if (g_fail_create_at > 0 && g_create_calls == g_fail_create_at) {
        if (ev) *ev = nullptr;
        return 1;
    }
    int slot = -1;
    for (int i = 0; i < 1024; ++i) {
        if (g_pool[i].id == 0) { slot = i; break; }
    }
    if (slot < 0) return 2;
    g_pool[slot].id = ++g_pool_next_id;
    if (ev) *ev = &g_pool[slot];
    ++g_create_ok;
    ++g_active_events;
    return cudaSuccess;
}

static int cudaEventDestroy(cudaEvent_t ev) {
    ++g_destroy_calls;
    if (!ev) { ++g_destroy_null; return cudaSuccess; }
    for (int i = 0; i < 1024; ++i) {
        if (&g_pool[i] == ev) {
            if (g_pool[i].id > 0) {
                g_pool[i].id = 0;
                --g_active_events;
                ++g_destroy_ok;
            } else {
                ++g_destroy_bad;
            }
            return cudaSuccess;
        }
    }
    ++g_destroy_bad;
    return 1;
}

static int cudaEventRecord(cudaEvent_t ev, cudaStream_t) {
    ++g_record_calls;
    if (!is_live_event(ev, nullptr)) { ++g_record_bad; return 1; }
    return cudaSuccess;
}

static int cudaEventSynchronize(cudaEvent_t ev) {
    ++g_sync_calls;
    if (!is_live_event(ev, nullptr)) { ++g_sync_bad; return 1; }
    return cudaSuccess;
}

static int cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
    ++g_elapsed_calls;
    int ia = -1, ib = -1;
    bool va = is_live_event(a, &ia);
    bool vb = is_live_event(b, &ib);
    if (!va || !vb) ++g_elapsed_bad;
    if (g_pair_n < 256) {
        g_pair_a[g_pair_n] = va ? ia : -1;
        g_pair_b[g_pair_n] = vb ? ib : -1;
        ++g_pair_n;
    }
    static const float vals[5] = {1.5f, 2.25f, 3.75f, 4.5f, 12.0f};
    if (ms) *ms = vals[(g_elapsed_calls - 1) % 5];
    return (va && vb) ? cudaSuccess : 1;
}
'''

CPP_DRIVER = r'''
static void print_pairs() {
    for (int i = 0; i < g_pair_n && i < 10; ++i) {
        if (i) std::printf(",");
        std::printf("%d:%d", g_pair_a[i], g_pair_b[i]);
    }
}

int main(int argc, char** argv) {
    const char* scenario = argc > 1 ? argv[1] : "full";
    if (argc > 2 && std::strcmp(argv[2], "active") == 0) g_capturing_status = 1;
    if (argc > 3) g_fail_create_at = std::atoi(argv[3]);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<std::size_t>(0x1000));
    if (std::strcmp(scenario, "full") == 0) {
        { QsaProf p; p.init(st, 16); p.mark(0); p.mark(1); p.mark(2); p.mark(3); p.mark(4);
          p.finish(7, 16, false, true); }
    } else if (std::strcmp(scenario, "full_sparse") == 0) {
        { QsaProf p; p.init(st, 16); p.mark(0); p.mark(1); p.mark(2); p.mark(3); p.mark(4);
          p.finish(9, 16, true, false); }
    } else if (std::strcmp(scenario, "nofp16") == 0) {
        { QsaProf p; p.init(st, 16); p.mark(0); p.mark(1); }
    } else if (std::strcmp(scenario, "rows1") == 0) {
        { QsaProf p; p.init(st, 1); p.mark(0); p.mark(1); p.finish(1, 1, false, false); }
    } else if (std::strcmp(scenario, "double_finish") == 0) {
        { QsaProf p; p.init(st, 16); p.mark(0); p.mark(1); p.mark(2); p.mark(3); p.mark(4);
          p.finish(7, 16, false, true); p.finish(7, 16, false, true); }
    } else if (std::strcmp(scenario, "fail_create") == 0) {
        { QsaProf p; p.init(st, 16); p.mark(0); p.mark(1); }
    } else if (std::strcmp(scenario, "counter_limit") == 0) {
        for (int i = 0; i < 27; ++i) {
            QsaProf p; p.init(st, 16); p.mark(0); p.finish(i, 16, false, false);
        }
    } else {
        std::printf("UNKNOWN_SCENARIO\n");
        return 2;
    }
    std::printf("RESULT create_calls=%d create_ok=%d destroy_calls=%d destroy_null=%d "
                "destroy_bad=%d active_left=%d record=%d record_bad=%d sync=%d sync_bad=%d "
                "elapsed=%d elapsed_bad=%d capture_calls=%d pairs=",
                g_create_calls, g_create_ok, g_destroy_calls, g_destroy_null,
                g_destroy_bad, g_active_events, g_record_calls, g_record_bad,
                g_sync_calls, g_sync_bad, g_elapsed_calls, g_elapsed_bad,
                g_capture_calls);
    print_pairs();
    std::printf("\n");
    return 0;
}
'''


def build_harness_cpp(src: str) -> str:
    clean = strip_cpp_comments(src)
    q4rows = extract_q4rows(clean)
    if q4rows is None:
        raise AssertionError("q4rows not found")
    sname, stext = extract_prof_struct(q4rows)
    if stext is None or sname is None:
        raise AssertionError("QsaProf struct not found")
    if sname != "QsaProf":
        # allow any struct name as long as we can alias it for driver
        stext = re.sub(r"\bstruct\s+" + re.escape(sname) + r"\b", "struct QsaProf", stext, count=1)
        stext = re.sub(r"~\s*" + re.escape(sname) + r"\b", "~QsaProf", stext)
    return CPP_PRELUDE + "\n" + stext + ";\n" + CPP_DRIVER


def compile_harness(cpp_src: str, td: Path, tag: str) -> Path:
    cpp_p = td / f"{tag}.cpp"
    exe = td / f"{tag}.bin"
    cpp_p.write_text(cpp_src, encoding="utf-8")
    r = subprocess.run(
        ["g++", "-std=c++20", "-O1", "-fsanitize=undefined",
         "-fno-sanitize-recover=all", "-o", str(exe), str(cpp_p)],
        capture_output=True, text=True, timeout=120,
    )
    if r.returncode != 0:
        raise AssertionError(f"harness compile failed ({tag}):\n{r.stderr[:3000]}")
    return exe


def run_scenario(
    exe: Path,
    scenario: str,
    env_value: Optional[str],
    capture: str = "none",
    fail_create_at: Optional[int] = None,
) -> Tuple[Dict[str, object], str, List[str]]:
    env = os.environ.copy()
    env.pop(ENV_NAME, None)
    if env_value is not None:
        env[ENV_NAME] = env_value
    cmd = [str(exe), scenario, capture]
    if fail_create_at is not None:
        cmd.append(str(fail_create_at))
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=20)
    if p.returncode != 0:
        raise AssertionError(f"harness rc={p.returncode} scenario={scenario} env={env_value!r}\n"
                             f"stdout={p.stdout[:1000]}\nstderr={p.stderr[:1000]}")
    m = re.search(r"^RESULT (.+)$", p.stdout, re.M)
    if not m:
        raise AssertionError(f"missing RESULT line: stdout={p.stdout!r}")
    fields: Dict[str, object] = {}
    for token in m.group(1).split():
        k, v = token.split("=", 1)
        fields[k] = v if k == "pairs" else int(v)
    err_lines = [ln for ln in p.stderr.splitlines() if ln.strip()]
    return fields, p.stderr, err_lines


# ---------------------------------------------------------------------------
# CCT tables
# ---------------------------------------------------------------------------

ZERO_FIELDS = {
    "create_calls": 0, "create_ok": 0, "destroy_calls": 0,
    "active_left": 0, "record": 0, "sync": 0, "elapsed": 0,
}

FULL_FIVEPACK = {
    "create_calls": 5, "create_ok": 5, "destroy_calls": 5, "destroy_null": 0,
    "destroy_bad": 0, "active_left": 0, "record": 5, "record_bad": 0,
    "sync": 1, "sync_bad": 0, "elapsed": 5, "elapsed_bad": 0,
    "pairs": "1:2,2:3,3:4,4:5,1:5",
}

FULL_LINE_NORMAL = (
    "[herd-prof-qsa] il=7 n=16 sparse=0 ph128=1: "
    "tot=12.000ms (lin=1.500 prep=2.250 attend=3.750 wo=4.500)"
)
FULL_LINE_SPARSE = (
    "[herd-prof-qsa] il=9 n=16 sparse=1 ph128=0: "
    "tot=12.000ms (lin=1.500 prep=2.250 attend=3.750 wo=4.500)"
)

# (case_id, scenario, env, capture, fail_at, expected_fields, expected_err_count, expected_line)
CCT_ROWS = [
    ("unset_full", "full", None, "none", None, ZERO_FIELDS, 0, None),
    ("empty_full", "full", "", "none", None, ZERO_FIELDS, 0, None),
    ("zero_full", "full", "0", "none", None, ZERO_FIELDS, 0, None),
    ("env1_active_full", "full", "1", "active", None, ZERO_FIELDS, 0, None),
    ("env1_none_full", "full", "1", "none", None, FULL_FIVEPACK, 1, FULL_LINE_NORMAL),
    ("env1_none_sparse", "full_sparse", "1", "none", None, FULL_FIVEPACK, 1, FULL_LINE_SPARSE),
    ("env1_none_nofp16", "nofp16", "1", "none", None, {
        "create_calls": 5, "create_ok": 5, "destroy_calls": 5, "destroy_null": 0,
        "destroy_bad": 0, "active_left": 0, "record": 2, "record_bad": 0,
        "sync": 0, "elapsed": 0,
    }, 0, None),
    ("env1_rows1", "rows1", "1", "none", None, ZERO_FIELDS, 0, None),
    ("env1_double_finish", "double_finish", "1", "none", None, {
        "create_ok": 5, "destroy_calls": 5, "active_left": 0,
        "record": 5, "sync": 1, "elapsed": 5,
    }, 1, FULL_LINE_NORMAL),
    ("env1_fail_create_at2", "fail_create", "1", "none", 2, {
        "create_calls": 2, "create_ok": 1, "destroy_calls": 1, "destroy_null": 0,
        "destroy_bad": 0, "active_left": 0, "record": 0, "sync": 0, "elapsed": 0,
    }, 0, None),
    ("env1_fail_create_at1", "fail_create", "1", "none", 1, {
        "create_calls": 1, "create_ok": 0, "destroy_calls": 0, "active_left": 0,
        "record": 0, "sync": 0, "elapsed": 0,
    }, 0, None),
    ("env1_counter_limit", "counter_limit", "1", "none", None, {
        "create_calls": 125, "create_ok": 125, "destroy_calls": 125,
        "destroy_null": 0, "destroy_bad": 0, "active_left": 0,
        "sync": 25, "elapsed": 125,
    }, 25, "[herd-prof-qsa]"),
]

# Malformed env strings must never enable profiling (strict "1" + '\0' check).
for _bad in ("10", "01", " 1", "1 ", "2", "true", "-1", "1x"):
    CCT_ROWS.append((f"env_bad_{_bad.strip() or 'blank'}_{len(_bad)}_x",
                     "full", _bad, "none", None, ZERO_FIELDS, 0, None))


# ---------------------------------------------------------------------------
# R3 static scalpel mutants
# ---------------------------------------------------------------------------

CAPTURE_BLOCK = (
    "            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;\n"
    "            if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess ||\n"
    "                cap != cudaStreamCaptureStatusNone) {\n"
    "                return;\n"
    "            }\n"
)
INIT_OLD = (
    "        void init(cudaStream_t stream, int rows) {\n"
    "            const char* env = std::getenv(\"HERD_MUSA_PROFILE_QSA\");\n"
    "            if (!env || !(env[0] == '1' && env[1] == '\\0') || rows < 2) return;\n"
    "            static int prof_qsa_cnt = 0;\n"
    "            if (prof_qsa_cnt >= 25) return;\n"
    "            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;\n"
    "            if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess ||\n"
    "                cap != cudaStreamCaptureStatusNone) {\n"
    "                return;\n"
    "            }\n"
    "            for (int i = 0; i < 5; ++i) {\n"
    "                if (cudaEventCreate(&ev[i]) != cudaSuccess) {\n"
    "                    for (int j = 0; j < i; ++j) {\n"
    "                        if (ev[j]) cudaEventDestroy(ev[j]);\n"
    "                    }\n"
    "                    return;\n"
    "                }\n"
    "            }\n"
    "            st = stream;\n"
    "            ++prof_qsa_cnt;\n"
    "            created = true;\n"
    "            active = true;\n"
    "        }\n"
)
INIT_REORDERED = (
    "        void init(cudaStream_t stream, int rows) {\n"
    "            const char* env = std::getenv(\"HERD_MUSA_PROFILE_QSA\");\n"
    "            if (!env || !(env[0] == '1' && env[1] == '\\0') || rows < 2) return;\n"
    "            static int prof_qsa_cnt = 0;\n"
    "            if (prof_qsa_cnt >= 25) return;\n"
    "            for (int i = 0; i < 5; ++i) {\n"
    "                if (cudaEventCreate(&ev[i]) != cudaSuccess) {\n"
    "                    for (int j = 0; j < i; ++j) {\n"
    "                        if (ev[j]) cudaEventDestroy(ev[j]);\n"
    "                    }\n"
    "                    return;\n"
    "                }\n"
    "            }\n"
    "            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;\n"
    "            if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess ||\n"
    "                cap != cudaStreamCaptureStatusNone) {\n"
    "                return;\n"
    "            }\n"
    "            st = stream;\n"
    "            ++prof_qsa_cnt;\n"
    "            created = true;\n"
    "            active = true;\n"
    "        }\n"
)

DTOR_OLD = (
    "        ~QsaProf() {\n"
    "            if (created) {\n"
    "                for (int i = 0; i < 5; ++i) {\n"
    "                    if (ev[i]) cudaEventDestroy(ev[i]);\n"
    "                }\n"
    "            }\n"
    "        }\n"
)

STATIC_MUTANTS: List[Tuple[str, str, str, str]] = [
    ("M01_ENV_VAR_NAME", '"HERD_MUSA_PROFILE_QSA"', '"HERD_MUSA_PROFILE_QSA_BROKEN"',
     "R1_PROF_ENV_VAR_MISSING"),
    ("M02_ENV_STRICT_ONE", r"!(env[0] == '1' && env[1] == '\0')", r"!(env[0] == '1')",
     "R1_PROF_ENV_STRICT_ONE_BAD"),
    ("M03_CAPTURE_GUARD_REMOVED", CAPTURE_BLOCK, "            // capture guard removed\n",
     "R1_PROF_CAPTURE_GUARD_MISSING"),
    ("M04_CAPTURE_AFTER_CREATE", INIT_OLD, INIT_REORDERED,
     "R1_PROF_CAPTURE_ORDER_BAD"),
    ("M05_DTOR_REMOVED", DTOR_OLD, "        // destructor removed\n",
     "R1_PROF_RAII_DTOR_MISSING"),
    ("M06_DTOR_DESTROY_REMOVED", "                    if (ev[i]) cudaEventDestroy(ev[i]);\n",
     "                    if (ev[i]) (void)ev[i];\n",
     "R1_PROF_RAII_DTOR_MISSING"),
    ("M07_COUNTER_GUARD_REMOVED", "            if (prof_qsa_cnt >= 25) return;\n",
     "            // counter guard removed\n",
     "R1_PROF_COUNTER_LIMIT_BAD"),
    ("M08_COUNTER_LIMIT_TOO_BIG", "if (prof_qsa_cnt >= 25) return;",
     "if (prof_qsa_cnt >= 9999) return;",
     "R1_PROF_COUNTER_LIMIT_BAD"),
    ("M09_COUNTER_INCREMENT_REMOVED", "            ++prof_qsa_cnt;\n",
     "            (void)prof_qsa_cnt;\n",
     "R1_PROF_COUNTER_INCREMENT_MISSING"),
    ("M10_MARKER_BROKEN", "[herd-prof-qsa]", "[herd-prof-qsaX]",
     "R1_PROF_MARKER_MISSING"),
    ("M11_FIELD_PREP_MISSING", "prep=%.3f", "prp=%.3f",
     "R1_PROF_FIELDS_BAD"),
    ("M12_FIELD_ATTEND_MISSING", "attend=%.3f", "attn=%.3f",
     "R1_PROF_FIELDS_BAD"),
    ("M13_FIELD_WO_MISSING", "wo=%.3f", "w_o=%.3f",
     "R1_PROF_FIELDS_BAD"),
    ("M14_MARK2_REMOVED", "        qprof.mark(2);\n", "",
     "R1_PROF_MARK_ORDER_BAD"),
    ("M15_MARK3_REMOVED", "        qprof.mark(3);\n", "",
     "R1_PROF_MARK_ORDER_BAD"),
    ("M16_MARK0_REMOVED", "    qprof.mark(0);\n", "",
     "R1_PROF_MARK_ORDER_BAD"),
    ("M17_MARK1_REMOVED", "    qprof.mark(1);\n", "",
     "R1_PROF_MARK_ORDER_BAD"),
    ("M18_SYNC_REMOVED", "            cudaEventSynchronize(ev[4]);\n", "",
     "R1_PROF_EVENT_API_MISSING"),
    ("M19_ELAPSED_TOT_REMOVED",
     "            cudaEventElapsedTime(&tot_ms, ev[0], ev[4]);\n", "",
     "R1_PROF_EVENT_API_MISSING"),
    ("M20_INIT_AFTER_MARK0",
     "    QsaProf qprof;\n    qprof.init(static_cast<cudaStream_t>(e->st_), n);\n    qprof.mark(0);",
     "    QsaProf qprof;\n    qprof.mark(0);\n    qprof.init(static_cast<cudaStream_t>(e->st_), n);",
     "R1_PROF_INIT_ORDER_BAD"),
    ("M21_EVENT_ARRAY_SIZE", "cudaEvent_t ev[5]{};", "cudaEvent_t ev[4]{};",
     "R1_PROF_EVENT_ARRAY_BAD"),
    ("M22_ACTIVE_FLAG_REMOVED", "        bool active = false;\n", "",
     "R1_PROF_ACTIVE_FLAG_MISSING"),
]

# Behavioral mutants caught only by the R2 harness (not by R1 static rules).
BEHAVIOR_MUTANTS: List[Tuple[str, str, str, str, Optional[str], str, str, int]] = [
    # (name, old, new, scenario, env, capture, fail_at_str, min_mismatch_count)
    ("B01_NO_ROWS_GUARD", " || rows < 2", "", "rows1", "1", "none", "", 1),
    ("B02_NO_REPORTED_GUARD", "if (!active || reported) return;",
     "if (!active) return;", "double_finish", "1", "none", "", 1),
    ("B03_WRONG_ELAPSED_PAIR", "cudaEventElapsedTime(&lin_ms, ev[0], ev[1]);",
     "cudaEventElapsedTime(&lin_ms, ev[0], ev[2]);", "full", "1", "none", "", 1),
    ("B04_NO_PARTIAL_CLEANUP",
     "                    for (int j = 0; j < i; ++j) {\n"
     "                        if (ev[j]) cudaEventDestroy(ev[j]);\n"
     "                    }\n",
     "", "fail_create", "1", "none", "2", 1),
    ("B05_MARK_NO_ACTIVE_GUARD", "if (active) cudaEventRecord(ev[idx], st);",
     "cudaEventRecord(ev[idx], st);", "full", None, "none", "", 1),
    ("B06_CAPTURE_COMPARE_INVERTED", "cap != cudaStreamCaptureStatusNone",
     "cap == cudaStreamCaptureStatusNone", "full", "1", "active", "", 1),
]


class TestWaveX31BProfileQsa(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = SEAMS_CUDA.read_text(encoding="utf-8")

    def test_r1_live_static_contract(self) -> None:
        errs = audit_r1(self.src)
        if errs:
            msg = "\n".join(f"  {rid}: {detail}" for rid, detail in errs)
            self.fail(f"R1 static contract violations ({len(errs)}):\n{msg}")

    def test_r2_behavioral_cct_and_raii_harness(self) -> None:
        with tempfile.TemporaryDirectory(prefix="herd_x31b_qa_") as td:
            td_p = Path(td)
            exe = compile_harness(build_harness_cpp(self.src), td_p, "live")
            for case_id, scenario, env_val, capture, fail_at, exp, err_n, exp_line in CCT_ROWS:
                with self.subTest(case=case_id):
                    fields, stderr_txt, lines = run_scenario(
                        exe, scenario, env_val, capture=capture, fail_create_at=fail_at)
                    for k, v in exp.items():
                        self.assertEqual(fields.get(k), v,
                                         f"[{case_id}] field {k}: got {fields.get(k)!r}, want {v!r} "
                                         f"(all={fields})")
                    self.assertEqual(len(lines), err_n,
                                     f"[{case_id}] stderr lines={lines!r}, want {err_n}")
                    if exp_line is not None:
                        self.assertIn(exp_line, stderr_txt,
                                      f"[{case_id}] missing expected profile line in stderr={stderr_txt!r}")

    def test_r3_static_mutants_killed(self) -> None:
        clean_errs = audit_r1(self.src)
        self.assertEqual(clean_errs, [], f"clean live source must pass: {clean_errs}")
        for name, old, new, expected_rule in STATIC_MUTANTS:
            with self.subTest(mutant=name):
                mutated = _replace_once(self.src, old, new, tag=name)
                self.assertNotEqual(mutated, self.src)
                errs = audit_r1(mutated)
                ids = [rid for rid, _ in errs]
                self.assertIn(expected_rule, ids,
                              f"{name}: expected rule {expected_rule}, got {ids} ({errs[:6]})")

    def test_r4_behavioral_mutants_killed_by_harness(self) -> None:
        # For each behavioral-only mutant, verify it diverges from the live contract
        # on the targeted scenario (the live contract itself is verified in test_r2).
        with tempfile.TemporaryDirectory(prefix="herd_x31b_mut_") as td:
            td_p = Path(td)
            for idx, (name, old, new, scenario, env_val, capture, fail_at_s, min_bad) in enumerate(BEHAVIOR_MUTANTS):
                with self.subTest(mutant=name):
                    mutated = _replace_once(self.src, old, new, tag=name)
                    exe = compile_harness(build_harness_cpp(mutated), td_p, f"mut{idx}")
                    fail_at = int(fail_at_s) if fail_at_s else None
                    fields, _stderr_txt, lines = run_scenario(
                        exe, scenario, env_val, capture=capture, fail_create_at=fail_at)
                    if name == "B01_NO_ROWS_GUARD":
                        self.assertNotEqual(fields.get("create_ok"), 0,
                                            "rows=1 must create 0 events in live code")
                    elif name == "B02_NO_REPORTED_GUARD":
                        self.assertNotEqual(len(lines), 1,
                                            "double finish must print only 1 line")
                    elif name == "B03_WRONG_ELAPSED_PAIR":
                        self.assertNotEqual(fields.get("pairs"), "1:2,2:3,3:4,4:5,1:5",
                                            "elapsed pair order must match segment mapping")
                    elif name == "B04_NO_PARTIAL_CLEANUP":
                        self.assertNotEqual(fields.get("destroy_calls"), 1,
                                            "partial create failure must destroy already-created events")
                    elif name == "B05_MARK_NO_ACTIVE_GUARD":
                        self.assertNotEqual(fields.get("record"), 0,
                                            "env unset must not record events")
                    elif name == "B06_CAPTURE_COMPARE_INVERTED":
                        self.assertNotEqual(fields.get("create_ok"), 0,
                                            "active capture must create 0 events")
                    else:
                        self.fail(f"unhandled behavioral mutant {name}")
                    self.assertGreaterEqual(min_bad, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
