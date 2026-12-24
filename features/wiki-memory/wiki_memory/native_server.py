"""Opt-in Wiki gateway with an owned single-slot Qwen4 engine."""
from __future__ import annotations

import argparse
from contextlib import closing, contextmanager
import hashlib
import json
import os
import tempfile
from pathlib import Path
from threading import RLock

from .archive import Archives
from .local_backend import LocalBackend
from .native_checkpoint import CheckpointEngine
from .server import Gateway
from .store import Keys, Store
from .weight_identity import identity as weights_identity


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


def engine_config_key(flags, env):
    """Fingerprint engine configuration, not the location of generated data."""
    config = dict(env)
    if "HERD_WIKI_TOKEN_BYTES" in config:
        # Keep the actual token-byte table bound to the engine and its images.
        # Each archive has its own copy, but directory spelling is not state.
        config["HERD_WIKI_TOKEN_BYTES"] = sha(Path(config["HERD_WIKI_TOKEN_BYTES"]))
    return key([flags, config])


# Local numerical modules loaded by each sidecar. Entrypoints may live in a
# relocated copy, so resolve siblings there, not in the gateway's checkout.
_SIDECAR_MODULES = (
    ("addressed_qsa_worker", "addressed_qsa", "global_qsa", "packed_qsa_rows", "qsa_edit"),
    ("cyclic_gdn_layer", "gdn_groups"),
    ("circular_qsa",),
)


def addressed_worker_manifest(sidecars):
    """Fingerprint the selected native programs and their local dependencies."""
    groups = []
    for path, modules in zip(sidecars, _SIDECAR_MODULES, strict=True):
        entry = path.resolve(strict=True)
        groups.append([sha(entry), [[name, sha(entry.with_name(name + ".py"))]
                                    for name in modules]])
    return {"workers": groups, "row_map": sha(Path(__file__).with_name("row_map.py"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("db", "keys", "engine", "weights", "tokenizer", "archives"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--objects",type=Path,help="private addressed model image store")
    parser.add_argument("--native-reader",type=Path)
    parser.add_argument("--cyclic-gdn-worker",type=Path)
    parser.add_argument("--cyclic-qsa-worker",type=Path)
    parser.add_argument("--read-context",type=int,help="physical capacity for Wiki queries")
    parser.add_argument("--port", type=int, default=8488)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--gpu-experts", type=int, default=None)
    parser.add_argument("--mapped-experts", action="store_true",
                        help="skip the optional pinned host copy of mapped expert weights")
    parser.add_argument("--vram-reserve", type=int, default=1536)
    parser.add_argument("--min-prefix", type=int, default=256)
    parser.add_argument("--archive-mib", type=int, default=4096, help="cap on published native archives")
    parser.add_argument("--page-anchors", action="store_true",
                        help="reuse exact earlier page anchors across Wiki revisions")
    parser.add_argument("--require-name-gate", action="store_true",
                        help="require an opt-in driver built with the Qwen4 first-name sampler gate")
    parser.add_argument("--engine-log", type=Path, help="optional private native diagnostic log")
    args = parser.parse_args()
    sidecars=(args.native_reader,args.cyclic_gdn_worker,args.cyclic_qsa_worker)
    if (args.objects is not None and (not all(sidecars) or not args.require_name_gate)) or (
            args.objects is None and (any(sidecars) or args.read_context is not None)):
        parser.error("addressed Wiki images require all native workers and --require-name-gate")
    if args.read_context is not None and not 64<=args.read_context<=args.context:
        parser.error("read context must fit within the initial native context")
    from serve.frontend import ChatTemplate
    from serve import server as native
    from tools.gguf_reader import GGUFFile

    os.umask(0o077)
    # This dedicated launcher owns its child only. Keep upstream's optional
    # whole-install orphan cleanup and file-cache eviction disabled here.
    os.environ["STRATA_KEEP_LEFTOVERS"] = "1"
    os.environ["STRATA_OOMD_ROOM"] = "0"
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
    if args.mapped_experts:
        env["STRATA_POLY_MIRROR"] = "0"
    if args.gpu_experts is not None:
        env["STRATA_GPU_EXPERTS"] = str(args.gpu_experts)
    upstream = Path(native.__file__).resolve().parent
    renderer = key([manifest(tokenizer), [[p, sha(upstream / p)] for p in ("server.py", "frontend.py")]])
    if args.require_name_gate:
        archive_root = args.archives.absolute()
        archive_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if archive_root.is_symlink() or archive_root.stat().st_uid != os.getuid() or archive_root.stat().st_mode & 0o077:
            parser.error("archive root must be private and owned by this user")
        path = archive_root / f"token-bytes-{renderer}.hex"
        if not path.is_file():
            with tempfile.TemporaryDirectory(dir=archive_root) as tmp:
                staged = Path(tmp) / "token-bytes.hex"
                with staged.open("x", encoding="ascii") as f:
                    for i in range(len(tok.tokens)):
                        f.write(tok.token_bytes(i).hex() + "\n")
                os.replace(staged, path)
        env["HERD_WIKI_TOKEN_BYTES"] = str(path)
    identity={"engine":sha(exe),"weights":weights_identity(model,lambda p:GGUFFile(p).metadata),
              "renderer":renderer,"config":engine_config_key(flags,env)}
    class WikiEngine(native.StrataEngine):
        @staticmethod
        def sampling_keys(sampling, *, hy4=False):
            options = native.StrataEngine.sampling_keys(sampling, hy4=hy4)
            return options + (" wiki_name_gate=1" if sampling.get("_herd_wiki_name_gate") is True else "")

    def service(engine):
        svc = native.Service(engine, tok, ChatTemplate(template), model_name=args.model, fit_max_tokens=False)
        if not svc.qwen4:
            raise ValueError("only the native Qwen4 template is supported")
        svc.set_family("qwen4")
        return svc

    def engine_flags(*,read=None,cycle=None):
        result=list(flags)
        if read is not None:
            result[result.index("--max-context")+1]=str(read)
        if cycle is not None:
            rows=int(cycle)
            if not 4<=rows<args.context:
                raise ValueError("the cyclic Wiki does not fit the configured initialization window")
            result[result.index("--prompt-batch")+1]=str(rows)
        return result

    @contextmanager
    def owned(private=None,*,read=None):
        child_env=dict(env,**(private or {}))
        # Never inherit launch settings from the user's shell over the
        # exact settings chosen for this private native server.
        for k,v in env.items():
            child_env[k]=v
        selected=engine_flags(read=read,cycle=child_env.get("HERD_WIKI_CYCLIC_WINDOW"))
        with closing(WikiEngine(str(exe), selected, env=child_env,
                                log=str(args.engine_log) if args.engine_log else None)) as engine:
            if args.require_name_gate and engine.info.get("wiki_name_gate")!=1:
                raise ValueError("the chosen driver does not implement native Wiki name gating")
            yield service(engine)

    if args.objects is not None:
        from .addressed_api import AddressedAPI
        from .addressed_publisher import AddressedPublisher
        from .cyclic_bootstrap import CyclicBootstrap

        physical=args.read_context or args.context
        lock=RLock()
        native_id=key(["causal-control-anchor-v1",identity,addressed_worker_manifest(sidecars),physical])
        def renderer_factory():
            return service(native.MockEngine(tok,[""],max_context=1<<20))
        api=AddressedAPI(db,args.objects,native_id,renderer_factory,
                         lambda e:owned(e,read=physical),args.native_reader,resident_context=physical)
        api.lock=lock
        publisher=AddressedPublisher(args.objects,native_id,renderer_factory,owned,
                                     args.native_reader,lock=lock,resident_context=args.context)
        bootstrap=CyclicBootstrap(db,args.objects,native_id,renderer_factory,owned,
                                  args.cyclic_gdn_worker,args.cyclic_qsa_worker,lock=lock)
        with Gateway(("127.0.0.1",args.port),db,keys,api,args.model,publisher=publisher,
                     bootstrap=bootstrap) as gateway:
            gateway.serve_forever()
        return

    archives = Archives(args.archives, identity, max_bytes=args.archive_mib * 1024**2)
    with owned() as svc:
        backend = LocalBackend(svc, CheckpointEngine(svc.engine, archives, native.SessionRefused,
                                                    min_tokens=args.min_prefix),
                               name_gate=args.require_name_gate, page_anchors=args.page_anchors)
        with Gateway(("127.0.0.1", args.port), db, keys, backend, args.model) as gateway:
            gateway.serve_forever()


if __name__ == "__main__":
    main()
