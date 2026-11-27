#!/usr/bin/env python3
"""Pre-flight audit for DFlash2 drafting on strata-poly.

This script does NOT measure a draft A/B, because the measurement is not
obtainable yet. Every invocation prints the four blocking facts:

  1. No wiring. features/dflash2 is not attached to strata-poly; the binary
     has no production DFlash2 feature registration. Setting the checkpoint
     variable does not establish that a drafter is active; verify the actual
     selected features and installed seams before measuring.
  2. No token timestamps. serve/server.py streams SSE text deltas. One delta
     can carry several tokens, one token, or a partial token; counting deltas
     measures chunking, not decoding.
  3. No acceptance counters on disk. The lookup seam keeps calls/drafted/
     fell_back in process memory (lookup_seam_stats). Nothing writes them to
     the engine log, so an "accepted=N proposed=M" line would have to be
     invented here.
  4. Environment across sudo. The service starts under "sudo -n -u kunweiz",
     which resets the environment unless --preserve-env is given, so
     HERD_DFLASH2_CHECKPOINT does not reach the engine.

Until 1-4 hold, the honest outputs are: the VRAM split, whether 8080 is
listening, the engine processes, the service config, and the checkpoint's
on-disk identity. A speed or precision number is not among them.

Usage:
    python3 tools/verify_dflash2.py --dry-run
    python3 tools/verify_dflash2.py --checkpoint <gguf>
Exit codes: 0 audit ran, 5 the A/B this audit would gate is not measurable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "runtime/sage-a1p5/strata-sage-a1p5.json"
MIB = 1024 * 1024

BLOCKERS = [
    "no wiring: features/dflash2 is not attached to strata-poly; "
    "HERD_SEAM_TRACE=1 prints 'no seams in this image'",
    "no token timestamps: server.py streams SSE text deltas, not per-token events",
    "no acceptance counters on disk: lookup_seam_stats() lives in process memory only",
    "sudo resets the environment: 'sudo -n -u' drops HERD_DFLASH2_CHECKPOINT "
    "unless --preserve-env is used",
]


def vram_mib() -> tuple[float, float]:
    total = used = 0.0
    for card in sorted(Path("/sys/class/drm").glob("card[0-9]*/device")):
        try:
            total += int((card / "mem_info_vram_total").read_text())
            used += int((card / "mem_info_vram_used").read_text())
        except OSError:
            continue
    return total / MIB, used / MIB


def port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1.0)
        return sock.connect_ex((host, port)) == 0


def engine_processes() -> list[str]:
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode()
        except OSError:
            continue
        if "strata-poly" in cmdline or "serve/server.py" in cmdline:
            found.append(entry.name + ": " + cmdline.strip())
    return found


def checkpoint_facts(path: str) -> dict:
    if not path:
        return {"path": None, "exists": False}
    file = Path(path)
    if not file.is_file():
        return {"path": path, "exists": False}
    digest = hashlib.sha256()
    with file.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return {"path": path, "exists": True, "bytes": file.stat().st_size,
            "sha256": digest.hexdigest()}


def config_facts(path: Path) -> dict:
    facts = {"path": str(path), "exists": path.is_file()}
    if not facts["exists"]:
        return facts
    try:
        facts["content"] = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        facts["error"] = str(error)
    return facts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--checkpoint", default=os.environ.get("DFLASH2_CHECKPOINT", ""))
    ap.add_argument("--dry-run", action="store_true",
                    help="accepted for symmetry; the audit is the only mode")
    args = ap.parse_args()

    total, used = vram_mib()
    audit = {
        "action": "audit only; no engine is started and no A/B is produced",
        "vram_total_mib": round(total),
        "vram_used_mib": round(used),
        "vram_free_mib": round(total - used),
        "service_listening": port_open(args.host, args.port),
        "engine_processes": engine_processes(),
        "config": config_facts(args.config),
        "checkpoint": checkpoint_facts(args.checkpoint),
        "blockers": BLOCKERS,
        "measurable": False,
    }
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    print("refusing to report a draft A/B: none of the four blockers above is resolved.\n"
          "A number produced now would measure this script, not the drafter.",
          file=sys.stderr)
    return 5


if __name__ == "__main__":
    raise SystemExit(main())
