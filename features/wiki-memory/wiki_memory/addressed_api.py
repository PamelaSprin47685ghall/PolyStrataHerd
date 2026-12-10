"""Private native addressed query adapter for the authenticated Wiki gateway."""
from __future__ import annotations

from contextlib import contextmanager, closing
from pathlib import Path
import tempfile
import os
import queue
import subprocess
from threading import Event,RLock
import time

from .backend import parse_frames
from .canonical_projection import plan_request_prefix
from .loop import ProtocolError, encode
from .model_image import Images, canonical


def import_image(engine,ids):
    """Use the owned single-slot process's existing ordered control channel."""
    if not ids or any(type(i) is not int or i<0 for i in ids):
        raise ProtocolError("invalid native image prefix")
    with engine._exclusive_control():
        try:
            with engine.wlock:
                engine.proc.stdin.write("WIKI_IMPORT_IMAGE " + ",".join(map(str,ids)) + "\n")
                engine.proc.stdin.flush()
            line=engine.lines.get(timeout=60)
        except (OSError,queue.Empty) as exc:
            engine.end_for_restart()
            raise ProtocolError("native image import did not respond") from exc
    p=line.split() if isinstance(line,str) else []
    if len(p)!=3 or p[:2]!=["WIKI_IMAGE_IMPORTED",str(len(ids))] or not p[2].isdigit():
        engine.end_for_restart()
        raise ProtocolError("native engine rejected the Wiki image")
    return int(p[2])


@contextmanager
def private_reader(program,directory,env):
    with open(directory/"reader.log","wb") as log:
        proc=subprocess.Popen([str(program),str(directory)],env=env,stdout=log,stderr=log)
        socket=directory/"reader.sock"
        try:
            until=time.monotonic()+10
            while not socket.is_socket():
                if proc.poll() is not None or time.monotonic()>=until:
                    raise ProtocolError("private addressed Wiki reader did not start")
                time.sleep(.025)
            yield socket
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


class AddressedAPI:
    """No prefix-replay fallback: every addressed request needs a valid image.

    The mutation publisher is independent and can stage a new revision while
    this adapter reads the immutable old one. This adapter does not itself
    publish writes or initialize missing snapshots.
    """

    def __init__(self,db,objects,model_identity,renderer_factory,engine_factory,
                 reader,*,name_gate=True,scratch=None):
        self.db=db
        self.root=Path(objects)
        self.model=model_identity
        self.renderer_factory=renderer_factory
        self.engine_factory=engine_factory
        self.reader=Path(reader).resolve(strict=True)
        self.name_gate=name_gate
        self.scratch=Path(scratch).resolve(strict=True) if scratch else None
        self.lock=RLock()

    def wiki_turn(self,payload,namespace,revision,wiki_messages,*,first_maintenance):
        from serve.server import EngineDied,EngineStarting,EngineStuck,openai_to_messages,openai_chunks,forced_call

        req=dict(payload)
        if self.name_gate and first_maintenance:
            req["_herd_wiki_name_gate"]=True
        with self.lock:
            snapshot=self.db.read(namespace)
            if snapshot.revision!=revision or snapshot.model_image is None or not wiki_messages:
                raise ProtocolError("requested addressed Wiki revision does not exist")
            renderer=self.renderer_factory()
            try:
                prefix=plan_request_prefix(snapshot.pages,req,renderer)
                depot=Images(self.root,namespace)
                image=depot.load(snapshot.model_image,revision=revision,model=self.model,token_digest=prefix.sha)
                if len(prefix.ids)!=len(image.layout):
                    raise ValueError("the addressed Wiki image has incorrect row count")
                with tempfile.TemporaryDirectory(prefix="wiki-api-",dir=self.scratch) as tmp:
                    tmp=Path(tmp)
                    def link(blob,_name):
                        with depot.open(blob):
                            return str(depot.root/blob)
                    pages={page_id:{"native_rows":link(v.kv,page_id+".rows"),
                                    "qsa_raw":link(v.index,page_id+".raw.npy")}
                           for page_id,v in image.pages.items()}
                    (tmp/"addressed.json").write_bytes(canonical({
                        "prefix_tokens":len(prefix.ids),"pages":pages,"layout":image.layout.manifest(),
                        "edited":[0,0],"retained":[0,0]}))
                    env={k:v for k,v in os.environ.items() if not k.startswith(("HERD_","STRATA_"))}
                    env.update(HERD_WIKI_ADDRESSED_DIR=str(tmp),HERD_WIKI_IMPORT_ROWS="not-staged",
                               HERD_WIKI_IMPORT_STATE=link(image.recurrent,"state"))
                    if image.raw_tail is not None:
                        env["HERD_WIKI_IMPORT_TAIL"]=link(image.raw_tail,"tail")
                    with private_reader(self.reader,tmp,env) as socket:
                        env["HERD_WIKI_ADDRESSED_SOCKET"]=str(socket)
                        with self.engine_factory(env) as svc:
                            cancel=Event()
                            m,t,kw=openai_to_messages(req)
                            force=svc.force_text(forced_call(req.get("tool_choice"),t))
                            ids,thinking,max_new=svc.prepare(m,t,kw,req.get("max_tokens"),
                                                               force=force,req=req,cancel=cancel)
                            if tuple(ids[:len(prefix.ids)])!=prefix.ids:
                                raise ProtocolError("native request has a different Wiki prefix")
                            import_image(svc.engine,prefix.ids)

                            def events():
                                with closing(openai_chunks(svc,req,ids,thinking,t,max_new,cancel,
                                                           force=force)) as chunks:
                                    for chunk in chunks:
                                        if chunk is not None:
                                            yield encode(chunk).encode()
                                yield b"[DONE]"

                            try:
                                with closing(events()) as stream:
                                    yield from parse_frames(stream)
                            finally:
                                cancel.set()
            except (OSError,ValueError,EngineDied,EngineStarting,EngineStuck) as exc:
                raise ProtocolError("addressed Wiki image or query failed validation") from exc
