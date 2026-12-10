"""Install a complete native circular Wiki image for one authenticated key."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock

from .canonical_projection import canonical_prefix
from .image_publish import stage_page, stage_revision
from .loop import ProtocolError
from .model_image import Images, canonical, digest
from .native_image_transport import export_rows, export_state, prefill_suffix
from .qsa_raw_tape import read_tape
from .row_map import Layout, Span
from .store import Conflict


def page_geometry(prefix):
    """Stable cyclic partition of the real Jinja controls and page intervals."""
    seen=set()
    ids=[digest(b"poly-wiki-cycle-control")]
    lengths=[prefix.controls]
    position=prefix.controls
    for name,start,end in prefix.pages:
        if start!=position or end<=start or name in seen:
            raise ValueError("the cyclic Wiki groups do not partition the prompt")
        seen.add(name)
        ids.append(digest(canonical(["poly-wiki-cycle-page",name])))
        lengths.append(end-start)
        position=end
    if position!=len(prefix.ids) or not 1<=prefix.controls<=position:
        raise ValueError("the cyclic Wiki groups do not cover the full prompt")
    return ids,lengths


class CyclicBootstrap:
    def __init__(self,db,objects,model,renderer_factory,engine_factory,gdn_worker,qsa_worker,
                 *,scratch=None,lock=None):
        self.db=db
        self.objects=Path(objects)
        self.model=model
        self.renderer_factory=renderer_factory
        self.engine_factory=engine_factory
        self.gdn_worker=Path(gdn_worker).resolve(strict=True)
        self.qsa_worker=Path(qsa_worker).resolve(strict=True)
        self.scratch=scratch
        self.lock=lock if lock is not None else RLock()

    def ensure(self,namespace):
        from serve.server import EngineDied,EngineStarting,EngineStuck

        try:
            with self.lock:
                snapshot=self.db.read(namespace)
                if snapshot.model_image is not None:
                    return
                prefix=canonical_prefix(snapshot.pages,self.renderer_factory())
                depot=Images(self.objects,namespace)
                pointer=self.stage(depot,prefix,snapshot.revision)
                try:
                    self.db.commit(namespace,snapshot,snapshot.pages,model_image=pointer)
                except Conflict:
                    # An independent process may have initialized this key.
                    # Never replace its published image or assume success if
                    # that competing write did not publish an actual image.
                    if self.db.read(namespace).model_image is None:
                        raise
        except (OSError,ValueError,EngineDied,EngineStarting,EngineStuck) as exc:
            raise ProtocolError("could not initialize the native circular Wiki") from exc

    def _capture(self,depot,path,label,ids,first,*,cycle=None,save_state=False):
        import numpy as np

        layers=tuple(range(3,40,4))
        total=len(ids)
        count=total-first
        rows,state,tape=(path/(label+ext) for ext in (".rows",".state",".raw"))
        env={k:v for k,v in os.environ.items() if not k.startswith(("HERD_","STRATA_"))}
        env.update(HERD_WIKI_QSA_RAW_TAPE=str(tape),HERD_WIKI_EXPORT_FIRST=str(first),
                   HERD_WIKI_EXPORT_COUNT=str(count),HERD_WIKI_EXPORT_PATH=str(rows))
        if save_state:
            env["HERD_WIKI_EXPORT_STATE"]=str(state)
        if cycle is not None:
            page_ids,lengths=cycle
            (path/"pages").write_text(" ".join(map(str,lengths))+"\n")
            (path/"page-ids").write_text("\n".join(page_ids)+"\n")
            env.update(HERD_WIKI_CYCLIC_COMPLETE="1",HERD_WIKI_CYCLIC_WINDOW=str(total),
                       HERD_WIKI_CYCLIC_GDN_DIR=str(path),
                       HERD_WIKI_CYCLIC_GDN_WORKER=str(self.gdn_worker),
                       HERD_WIKI_CYCLIC_QSA_WORKER=str(self.qsa_worker))
        with self.engine_factory(env) as svc:
            prefill_suffix(svc.engine,(),ids)
            export_rows(svc.engine,count,rows)
            if save_state:
                export_state(svc.engine,total,state)
        index=path/(label+".npy")
        with tape.open("rb") as f:
            raw,_,(width,ratio,_,_,_)=read_tape(f,count=total,layers=layers)
        np.save(index,raw[:,first:],allow_pickle=False)
        with rows.open("rb") as packed,index.open("rb") as projections:
            ident,page=stage_page(depot,count,packed,projections)
        recurrent=None
        if save_state:
            with state.open("rb") as rnn:
                recurrent=depot.put(rnn)
        return ident,page,recurrent,(ratio,len(layers),width)

    def stage(self,depot,prefix,revision):
        cycle=page_geometry(prefix)
        n=len(prefix.ids)
        if not 4<=n<=8192:
            raise ValueError("the full native circular initialization window is unavailable")
        controls=prefix.controls
        with TemporaryDirectory(prefix="wiki-cyclic-bootstrap-",dir=self.scratch) as root:
            path=Path(root)
            ident,page,recurrent,geometry=self._capture(
                depot,path,"controls",prefix.ids[:controls],0,save_state=not prefix.pages)
            spans=[Span(ident,0,controls,0)]
            pages={ident:page}
            if prefix.pages:
                # The tool protocol is an immutable causal anchor, not a Wiki
                # fact. Keep its exact K/V and index rows; only retain cyclic
                # representations of the pages and the shared recurrent state.
                ident,page,recurrent,cyclic_geometry=self._capture(
                    depot,path,"cycle",prefix.ids,controls,cycle=cycle,save_state=True)
                if cyclic_geometry!=geometry:
                    raise ValueError("native control and circular Wiki geometry differ")
                spans.append(Span(ident,0,n-controls,controls))
                pages[ident]=page
            ratio,layers,width=geometry
            return stage_revision(depot,Layout(tuple(spans)),pages,recurrent,
                                  prefix,self.model,revision,ratio=ratio,layers=layers,width=width)
