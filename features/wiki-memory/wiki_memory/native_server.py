"""Opt-in Wiki gateway with an owned single-slot Qwen4 engine."""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path

from .archive import Archives
from .local_backend import LocalBackend
from .native_checkpoint import CheckpointEngine
from .server import Gateway
from .store import Keys, Store


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def manifest(root):
    # Read tokenizer assets by their relative names; a moved directory with
    # identical content has the same renderer identity.
    return [[str(p.relative_to(root)), sha(p)]
            for p in sorted(root.rglob("*")) if p.is_file()]


def key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("db", "keys", "engine", "weights", "tokenizer", "archives"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--port", type=int, default=8488)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--gpu-experts", type=int, default=None)
    parser.add_argument("--vram-reserve", type=int, default=1536)
    parser.add_argument("--min-prefix", type=int, default=256)
    parser.add_argument("--archive-mib", type=int, default=4096, help="cap on published native archives")
    parser.add_argument("--engine-log", type=Path, help="optional private native diagnostic log")
    args = parser.parse_args()
    from serve.frontend import ChatTemplate
    from serve import server as native

    os.umask(0o077)
    keys = Keys(json.loads(args.keys.read_text()))
    db = Store(args.db)
    model = args.weights.resolve(strict=True)
    exe = args.engine.resolve(strict=True)
    tokenizer = args.tokenizer.resolve(strict=True)
    template = tokenizer / "chat_template.jinja"
    if exe.name != "strata-poly" or not template.is_file() or not (tok := native.load_tokenizer(tokenizer)):
        parser.error("stock strata-poly and the matching complete native tokenizer/template are required")
    if min(args.context, args.threads, args.min_prefix, args.archive_mib) < 1 or args.vram_reserve < 0:
        parser.error("invalid engine limits")
    flags = ["--model", str(model), "--serve", "--batch", "0", "--no-draft", "--lookup", "0",
             "--max-context", str(args.context), "--kv", "q8_0", "--no-graphs", "--prompt-batch", "64",
             "--threads", str(args.threads), "--vram-reserve-mib", str(args.vram_reserve)]
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("HERD_", "STRATA_")) and k in {"PATH", "HOME", "LANG", "LD_LIBRARY_PATH",
                                                              "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"}}
    env["HERD_MODULES"] = "none"
    if args.gpu_experts is not None:
        env["STRATA_GPU_EXPERTS"] = str(args.gpu_experts)
    upstream = Path(native.__file__).resolve().parent
    archives = Archives(args.archives, {
        "engine": sha(exe), "weights": sha(model),
        "renderer": key([manifest(tokenizer), [[p, sha(upstream / p)] for p in ("server.py", "frontend.py")]]),
        "config": key([flags, env]),
    }, max_bytes=args.archive_mib * 1024**2)
    with closing(native.StrataEngine(str(exe), flags, env=env,
                                          log=str(args.engine_log) if args.engine_log else None)) as engine:
        svc = native.Service(engine, tok, ChatTemplate(template), model_name=args.model, fit_max_tokens=False)
        if not svc.qwen4:
            parser.error("only the native Qwen4 template is supported")
        svc.set_family("qwen4")
        backend = LocalBackend(svc, CheckpointEngine(engine, archives, native.SessionRefused,
                                                    min_tokens=args.min_prefix))
        with Gateway(("127.0.0.1", args.port), db, keys, backend, args.model) as gateway:
            gateway.serve_forever()


if __name__ == "__main__":
    main()
