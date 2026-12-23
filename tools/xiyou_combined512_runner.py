"""Collect a xiyou combined 512-token artifact from one ``strata-poly --serve`` process.

The runner launches one engine process, waits for ``READY``, then drives:

  1. warmup ``GEN`` (default 8 tokens),
  2. solo ``GEN`` (default 512 tokens),
  3. ``BGEN`` slot 0 and slot 1 (each default 512 tokens) on two prompts.

Every stdout line is recorded with ``time.monotonic_ns()`` in ``ticks``.  The
artifact written to ``--out`` has the shape expected by
``tools/xiyou_combined512.py``::

    {"meta": {...}, "ticks": [[time_ns, line], ...], "stderr": "..."}

The runner only collects evidence; it does not judge the throughput gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

ARMS = ("native_mtp", "df2_dual")

BASE_ENV = {
    "HERD_MODULES": "grouped-moe,leapquant-v3,turboquant-kv,batch-copy-draft",
    "HERD_LEAP": "1",
    "HERD_TQ_KV": "saw4k4v",
}

DF2_ENV = {
    "HERD_MUSA_DFLASH2_DIR": "/home/kunweiz/models/Qwen4-35B-A3B-DFlash2-gguf2st",
    "HERD_MUSA_FAST_DF2": "1",
    "HERD_MUSA_DF2_DUAL": "1",
}

ENGINE_ARGS = [
    "--serve",
    "--layer-split", "22",
    "--kv", "q8_0",
    "--max-context", "4096",
    "--batch", "8",
    "--batch-mtp",
    "--lookup", "0",
    "--window", "8",
]

_STRIP_PREFIXES = ("HERD_", "MUSA_", "STRATA_")


def build_cmd(exe: str, model: str) -> list[str]:
    return [str(exe), "--model", str(model), *ENGINE_ARGS]


def build_engine_env(arm: str) -> dict[str, str]:
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm!r}")
    env = {
        key: value
        for key, value in os.environ.items()
        if not (key.startswith(_STRIP_PREFIXES) or key == "LD_PRELOAD")
    }
    env.update(BASE_ENV)
    if arm == "df2_dual":
        env.update(DF2_ENV)
    return env


def relevant_env(env: dict[str, str]) -> dict[str, str]:
    return {
        key: value
        for key, value in sorted(env.items())
        if key.startswith(_STRIP_PREFIXES) or key == "LD_PRELOAD"
    }


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_id_list(value: Any) -> bool:
    return isinstance(value, list) and len(value) > 0 and all(_is_int(v) for v in value)


def _collect_id_lists(obj: Any) -> list[list[int]]:
    if _is_id_list(obj):
        return [list(obj)]
    if isinstance(obj, list):
        out: list[list[int]] = []
        for item in obj:
            out.extend(_collect_id_lists(item))
        return out
    if isinstance(obj, dict):
        if "slot0" in obj or "slot1" in obj:
            out: list[list[int]] = []
            for key in ("slot0", "slot1"):
                if key not in obj:
                    continue
                sub = _collect_id_lists(obj[key])
                if not sub:
                    raise ValueError(f"no token ids for {key!r}")
                out.append(sub[0])
            return out
        for key in ("ids", "prompts", "prompt", "warmup"):
            if key in obj:
                sub = _collect_id_lists(obj[key])
                if sub:
                    return sub
        out = []
        for value in obj.values():
            out.extend(_collect_id_lists(value))
        return out
    return []


def load_prompt_slots(path: str) -> tuple[list[int], list[int]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    lists = _collect_id_lists(data)
    if not lists:
        raise ValueError(f"no token id lists found in {path}")
    if len(lists) == 1:
        return list(lists[0]), list(lists[0])
    return list(lists[0]), list(lists[1])


def load_warmup_ids(path: str) -> list[int]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    lists = _collect_id_lists(data)
    if not lists:
        raise ValueError(f"no token id list found in {path}")
    return list(lists[0])


def build_gen_line(kind: str, max_new: int, ids: Sequence[int]) -> str:
    if int(max_new) < 1:
        raise ValueError("max_new must be positive")
    ids_text = ",".join(str(int(t)) for t in ids)
    if not ids_text:
        raise ValueError("prompt ids must not be empty")
    return f"{kind} {int(max_new)} temperature=0 top_k=0 seed=42 {ids_text}"


def _md5_file(path: str) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _Timeout(Exception):
    def __init__(self, stage: str) -> None:
        super().__init__(f"timeout in stage {stage}")
        self.stage = stage


class _Eof(Exception):
    def __init__(self, stage: str) -> None:
        super().__init__(f"stdout closed in stage {stage}")
        self.stage = stage


class _EngineProc:
    def __init__(self, cmd: Sequence[str], env: dict[str, str]) -> None:
        self.proc = subprocess.Popen(
            list(cmd),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            bufsize=1,
            env=env,
        )
        self.ticks: list[list[Any]] = []
        self._lines: queue.Queue[tuple[int, str] | None] = queue.Queue()
        self._stderr_parts: list[str] = []
        self._read_errors: list[Exception] = []
        self._last_ns = 0
        self._stdout_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()
        self._finished = False

    def _read_stdout(self) -> None:
        stream = self.proc.stdout
        try:
            while stream is not None:
                raw = stream.readline()
                if raw == "":
                    break
                line = raw.rstrip("\r\n")
                now = time.monotonic_ns()
                if now <= self._last_ns:
                    now = self._last_ns + 1
                self._last_ns = now
                self.ticks.append([now, line])
                self._lines.put((now, line))
        except Exception as exc:
            self._read_errors.append(exc)
        finally:
            self._lines.put(None)

    def _read_stderr(self) -> None:
        stream = self.proc.stderr
        if stream is None:
            return
        try:
            for raw in stream:
                self._stderr_parts.append(raw)
        except Exception as exc:
            self._read_errors.append(exc)

    def send(self, line: str) -> None:
        stdin = self.proc.stdin
        if stdin is None:
            raise RuntimeError("engine stdin is not available")
        stdin.write(line + "\n")
        stdin.flush()

    def wait_until(
        self,
        predicate: Callable[[str], bool],
        deadline: float,
        stage: str,
        *,
        guard: Callable[[], None] | None = None,
    ) -> str:
        while True:
            if guard is not None:
                guard()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _Timeout(stage)
            try:
                item = self._lines.get(timeout=min(0.2, remaining))
            except queue.Empty:
                if self.proc.poll() is not None and not self._stdout_thread.is_alive():
                    try:
                        item = self._lines.get_nowait()
                    except queue.Empty:
                        raise _Eof(stage) from None
                else:
                    continue
            if item is None:
                raise _Eof(stage)
            _t, line = item
            if predicate(line):
                return line

    def _close_stdin(self) -> None:
        stdin = self.proc.stdin
        if stdin is not None and not stdin.closed:
            try:
                stdin.close()
            except Exception:
                pass

    def kill(self) -> None:
        if self.proc.poll() is None:
            try:
                self.proc.terminate()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                try:
                    self.proc.kill()
                except Exception:
                    pass
                try:
                    self.proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
        self._close_stdin()

    def shutdown_gracefully(self, deadline: float) -> None:
        self._close_stdin()
        if self.proc.poll() is None:
            grace = max(1.0, min(30.0, deadline - time.monotonic()))
            try:
                self.proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                self.kill()
        self.finish()

    def quit_and_wait(self) -> None:
        """For MUSA, never send a signal, even if a measurement has timed out."""
        try:
            if self.proc.poll() is None:
                self.send("QUIT")
        except BrokenPipeError:
            pass
        finally:
            self._close_stdin()
            self.proc.wait()
            self.finish()
        if self._read_errors:
            raise RuntimeError("could not read complete engine output") from self._read_errors[0]

    def finish(self) -> None:
        if self._finished:
            return
        self._finished = True
        if self.proc.poll() is None:
            self.kill()
        self._close_stdin()
        self._stdout_thread.join(timeout=10.0)
        self._stderr_thread.join(timeout=10.0)
        for stream in (self.proc.stdout, self.proc.stderr):
            if stream is not None and not stream.closed:
                try:
                    stream.close()
                except Exception:
                    pass

    def stderr_text(self) -> str:
        return "".join(self._stderr_parts)


def _is_ready_line(line: str) -> bool:
    parts = line.split()
    return bool(parts) and parts[0] == "READY"


def _run_gen(session: _EngineProc, max_new: int, ids: Sequence[int], deadline: float, stage: str) -> str:
    session.send(build_gen_line("GEN", max_new, ids))
    return session.wait_until(lambda line: line.split()[:1] == ["DONE"], deadline, stage)


def _run_bgen_slot(
    session: _EngineProc,
    slot: int,
    max_new: int,
    ids: Sequence[int],
    deadline: float,
    stage: str,
) -> str:
    session.send(build_gen_line(f"BGEN {slot}", max_new, ids))

    def is_badm(line: str) -> bool:
        parts = line.split()
        return len(parts) >= 2 and parts[0] == "BADM" and parts[1] == str(slot)

    return session.wait_until(is_badm, deadline, stage)


def _wait_bdones(session: _EngineProc, slots: Sequence[int], deadline: float) -> None:
    needed = set(slots)
    closed: set[int] = set()

    def is_done(line: str) -> bool:
        parts = line.split()
        if len(parts) >= 2 and parts[0] == "BDONE":
            try:
                slot = int(parts[1])
            except ValueError:
                slot = None
            if slot in needed:
                closed.add(slot)
        return needed.issubset(closed)

    session.wait_until(is_done, deadline, "bdone")


def _collect_error_lines(ticks: Sequence[Sequence[Any]], stderr_text: str) -> list[str]:
    found: list[str] = []
    for _t, line in ticks:
        if isinstance(line, str):
            stripped = line.lstrip()
            if stripped.startswith("ERR") or stripped.startswith("FATAL"):
                found.append(line)
    for raw in stderr_text.splitlines():
        stripped = raw.lstrip()
        if stripped.startswith("ERR") or stripped.startswith("FATAL"):
            found.append(raw)
    return found


def _write_artifact(out_path: str, artifact: dict[str, Any]) -> None:
    path = Path(out_path)
    if str(path.parent):
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_collection(
    *,
    exe: str,
    model: str,
    arm: str,
    prompt_ids_file: str,
    warmup_ids_file: str,
    out_path: str,
    timeout: float = 1800.0,
    expected_n: int = 512,
    warmup: int = 8,
) -> int:
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm!r}")
    if int(expected_n) < 1:
        raise ValueError("expected_n must be positive")
    if int(warmup) < 1:
        raise ValueError("warmup must be positive")
    if float(timeout) <= 0.0:
        raise ValueError("timeout must be positive")

    slot_ids = load_prompt_slots(prompt_ids_file)
    solo_ids = slot_ids[0]
    warmup_ids = load_warmup_ids(warmup_ids_file)
    cmd = build_cmd(exe, model)
    env = build_engine_env(arm)
    binary_md5 = _md5_file(exe)
    started = time.monotonic()
    deadline = started + float(timeout)

    completed = False
    timeout_hit = False
    timeout_stage: str | None = None
    eof_hit = False
    eof_stage: str | None = None
    error_message: str | None = None
    session: _EngineProc | None = None

    try:
        session = _EngineProc(cmd, env)
        session.wait_until(_is_ready_line, deadline, "ready")
        _run_gen(session, int(warmup), warmup_ids, deadline, "warmup")
        _run_gen(session, int(expected_n), solo_ids, deadline, "solo")
        _run_bgen_slot(session, 0, int(expected_n), slot_ids[0], deadline, "bgen0")
        _run_bgen_slot(session, 1, int(expected_n), slot_ids[1], deadline, "bgen1")
        _wait_bdones(session, (0, 1), deadline)
        completed = True
        try:
            session.send("QUIT")
        except Exception:
            pass
        session.shutdown_gracefully(deadline)
    except _Timeout as exc:
        timeout_hit = True
        timeout_stage = exc.stage
        if session is not None:
            session.kill()
            session.finish()
    except _Eof as exc:
        eof_hit = True
        eof_stage = exc.stage
        if session is not None:
            session.finish()
    except Exception as exc:
        error_message = f"{type(exc).__name__}: {exc}"
        if session is not None:
            session.kill()
            session.finish()

    if session is not None:
        session.finish()
        ticks = session.ticks
        stderr_text = session.stderr_text()
        returncode = session.proc.returncode if session.proc.returncode is not None else -1
    else:
        ticks = []
        stderr_text = ""
        returncode = -1

    errors = _collect_error_lines(ticks, stderr_text)
    meta: dict[str, Any] = {
        "returncode": int(returncode),
        "arm": arm,
        "binary_md5": binary_md5,
        "cmd": cmd,
        "env": relevant_env(env),
        "prompt_len": {
            "warmup": len(warmup_ids),
            "solo": len(solo_ids),
            "slot0": len(slot_ids[0]),
            "slot1": len(slot_ids[1]),
        },
        "expected_n": int(expected_n),
        "warmup": int(warmup),
        "completed": completed,
        "timeout": timeout_hit,
        "timeout_stage": timeout_stage,
        "eof": eof_hit,
        "eof_stage": eof_stage,
        "errors": errors,
        "wall_s": round(time.monotonic() - started, 3),
    }
    if error_message is not None:
        meta["error"] = error_message

    artifact = {"meta": meta, "ticks": ticks, "stderr": stderr_text}
    _write_artifact(out_path, artifact)

    ok = completed and not timeout_hit and not eof_hit and error_message is None and returncode == 0
    return 0 if ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Collect a xiyou combined 512-token artifact from one strata-poly --serve run."
    )
    parser.add_argument("--exe", required=True, help="path to strata-poly")
    parser.add_argument("--model", required=True, help="path to the GGUF model")
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--out", required=True, help="artifact JSON output path")
    parser.add_argument(
        "--prompt-ids-file",
        required=True,
        help="JSON with two prompt id lists (slot0, slot1)",
    )
    parser.add_argument("--warmup-ids-file", required=True, help="JSON with the warmup prompt id list")
    parser.add_argument("--timeout", type=float, default=1800.0, help="overall timeout in seconds")
    parser.add_argument(
        "--expected-n",
        type=int,
        default=512,
        help="tokens per GEN/BGEN (tests/short gates only; default 512)",
    )
    parser.add_argument("--warmup", type=int, default=8, help="warmup tokens (default 8)")
    args = parser.parse_args(argv)
    try:
        return run_collection(
            exe=args.exe,
            model=args.model,
            arm=args.arm,
            prompt_ids_file=args.prompt_ids_file,
            warmup_ids_file=args.warmup_ids_file,
            out_path=args.out,
            timeout=args.timeout,
            expected_n=args.expected_n,
            warmup=args.warmup,
        )
    except Exception as exc:
        print(f"xiyou_combined512_runner: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
