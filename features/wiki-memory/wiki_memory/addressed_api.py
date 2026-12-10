"""Private native addressed query adapter for the authenticated Wiki gateway."""
from __future__ import annotations

from contextlib import contextmanager, closing
from pathlib import Path
import tempfile
import os
import subprocess
from threading import Event,RLock
import time

from .backend import parse_frames
from .canonical_projection import plan_request_prefix
from .loop import ProtocolError, encode
from .model_image import Images, canonical, key
from .native_image_transport import import_image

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


@contextmanager
def addressed_reader(program,directory,depot,image,*,extra_env=None):
    """Expose one immutable image to an owned engine, without copying rows."""
    def object_path(blob):
        # Images.load validated each object's hash and private ownership.
        # Only exact content-addressed paths are handed to the native reader.
        return str(depot.root/key(blob))
    pages={page_id:{"native_rows":object_path(page.kv),"qsa_raw":object_path(page.index)}
           for page_id,page in image.pages.items()}
    (directory/"addressed.json").write_bytes(canonical({
        "prefix_tokens":len(image.layout),"pages":pages,"layout":image.layout.manifest(),
        "edited":[0,0],"retained":[0,0]}))
    env={k:v for k,v in os.environ.items() if not k.startswith(("HERD_","STRATA_"))}
    if extra_env:
        env.update(extra_env)
    env.update(HERD_WIKI_ADDRESSED_DIR=str(directory),HERD_WIKI_IMPORT_ROWS="not-staged",
               HERD_WIKI_IMPORT_STATE=object_path(image.recurrent))
    env.pop("HERD_WIKI_IMPORT_TAIL",None)
    if image.raw_tail is not None:
        env["HERD_WIKI_IMPORT_TAIL"]=object_path(image.raw_tail)
    with private_reader(program,directory,env) as socket:
        env["HERD_WIKI_ADDRESSED_SOCKET"]=str(socket)
        yield env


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
                    with addressed_reader(self.reader,tmp,depot,image) as env:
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
