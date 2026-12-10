"""Native write primitive: import, advance the actual receipt, export only its tail."""
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .addressed_api import addressed_reader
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
    state: str
    ratio: int
    layers: int
    width: int


def advance(depot,image,base,receipt,reader,engine_factory,*,repair=(),scratch=None):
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
    first,end=len(base),len(repaired)
    count=end-first
    # Match the Qwen4-35B-A3B attention-layer geometry of the owned driver.
    layers=tuple(range(3,40,4))
    with TemporaryDirectory(prefix="wiki-native-write-",dir=scratch) as root:
        path=Path(root)
        rows,state,tape=path/"donor.rows",path/"evolved.state",path/"donor.raw"
        env={"HERD_WIKI_QSA_RAW_TAPE":str(tape),
             "HERD_WIKI_EXPORT_FIRST":str(first),"HERD_WIKI_EXPORT_COUNT":str(count),
             "HERD_WIKI_EXPORT_PATH":str(rows),"HERD_WIKI_EXPORT_STATE":str(state)}
        with addressed_reader(reader,path,depot,image,extra_env=env) as private:
            with engine_factory(private) as svc:
                import_image(svc.engine,base)
                prefill_suffix(svc.engine,base,prefix)
                export_state(svc.engine,len(prefix),state)
                if repair:
                    # Repair token projections are donors only. The staged
                    # recurrent state is still exactly the real receipt state.
                    prefill_suffix(svc.engine,prefix,repaired)
                export_rows(svc.engine,count,rows)
        with tape.open("rb") as source:
            raw,_,(width,ratio,_,_,_)=read_tape(source,start=first,count=end,layers=layers)
        index=path/"donor.npy"
        np.save(index,raw,allow_pickle=False)
        with rows.open("rb") as packed,index.open("rb") as projections:
            blob,page=stage_page(depot,count,packed,projections)
        with state.open("rb") as recurrent:
            return NativeAdvance(Span(blob,0,count,first),page,depot.put(recurrent),
                                 ratio,len(layers),width)
