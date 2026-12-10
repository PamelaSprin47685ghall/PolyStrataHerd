"""Native write primitive: import, advance the actual receipt, export only its tail."""
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .addressed_api import addressed_reader, resident_query
from .image_publish import stage_page
from .loop import ProtocolError
from .model_image import PageData
from .native_image_transport import export_rows, export_state, import_image, prefill_suffix
from .qsa_raw_tape import read_tape
from .row_map import Span


@dataclass(frozen=True)
class NativeAdvance:
    donor: Span
    page: PageData
    state: str | None
    ratio: int
    layers: int
    width: int


def advance(depot,image,base,receipt,reader,engine_factory,*,repair=(),scratch=None,resident_context=None,capture_state=True):
    """Evolve from the committed state, leaving retained physical pages alone.

    This only admits an append to the exact imported token history. The caller
    separately verifies and maps target-side edit spans before publication.
    """
    import numpy as np

    if (len(base)!=len(image.layout) or len(receipt)<=len(base)
            or tuple(receipt[:len(base)])!=tuple(base)):
        raise ProtocolError("maintenance receipt does not extend its declared Wiki image")
    prefix=tuple(receipt)
    repaired=(*prefix,*repair)
    logical=len(base)
    first=(logical if resident_context is None else
           resident_query(logical,len(repaired),1,resident_context))
    clipped=logical-first
    live_base=tuple(base[clipped:])
    live_receipt=prefix[clipped:]
    live_repair=repaired[clipped:]
    end=len(live_repair)
    count=end-first
    # Match the Qwen4-35B-A3B attention-layer geometry of the owned driver.
    layers=tuple(range(3,40,4))
    with TemporaryDirectory(prefix="wiki-native-write-",dir=scratch) as root:
        path=Path(root)
        rows,state,tape=path/"donor.rows",path/"evolved.state",path/"donor.raw"
        env={"HERD_WIKI_QSA_RAW_TAPE":str(tape),
             "HERD_WIKI_EXPORT_FIRST":str(first),"HERD_WIKI_EXPORT_COUNT":str(count),
             "HERD_WIKI_EXPORT_PATH":str(rows),"HERD_WIKI_EXPORT_STATE":str(state)}
        with addressed_reader(reader,path,depot,image,resident=first,extra_env=env) as private:
            with engine_factory(private) as svc:
                if end>=svc.engine.max_context:
                    raise ProtocolError("native receipt exceeds its physical working window")
                import_image(svc.engine,live_base)
                prefill_suffix(svc.engine,live_base,live_receipt)
                if capture_state:
                    export_state(svc.engine,len(live_receipt),state)
                if repair:
                    # Synthetic reads and seam projections are donors only. The staged
                    # recurrent state is still exactly the real receipt state.
                    prefill_suffix(svc.engine,live_receipt,live_repair)
                export_rows(svc.engine,count,rows)
        with tape.open("rb") as source:
            raw,_,(width,ratio,_,_,_)=read_tape(source,start=first,count=end,layers=layers)
        index=path/"donor.npy"
        np.save(index,raw,allow_pickle=False)
        with rows.open("rb") as packed,index.open("rb") as projections:
            blob,page=stage_page(depot,count,packed,projections)
        recurrent=None
        if capture_state:
            with state.open("rb") as stream:
                recurrent=depot.put(stream)
        # Packed K was written in the engine's *physical* coordinates.
        # The indexed reader rebases it from that position as needed.
        return NativeAdvance(Span(blob,0,count,first),page,recurrent,ratio,len(layers),width)
