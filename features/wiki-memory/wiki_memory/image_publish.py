"""Publish an addressed revision without packing or re-encoding retained rows."""
from .model_image import ModelImage, PageData, canonical, digest
from .row_map import Layout


def stage_page(depot, rows, packed, raw_index):
    """Name an immutable physical artifact by both buffers and its row count."""
    if type(rows) is not int or rows<1:
        raise ValueError("invalid addressed donor row count")
    page=PageData(rows,depot.put(packed),depot.put(raw_index))
    return digest(canonical([page.rows,page.kv,page.index])),page


def _raw_tail(depot,layout,pages,ratio,layers,width):
    """Republish only the incomplete QSA group in final logical row order."""
    import numpy as np

    remainder=len(layout)%ratio
    if not remainder:
        return None
    tail=[]
    sources={}
    for span in layout.between(len(layout)-remainder,len(layout)):
        page=pages[span.artifact]
        arr=sources.get(page.index)
        if arr is None:
            with depot.open(page.index):
                arr=np.load(depot.root/page.index,mmap_mode="r",allow_pickle=False)
            if arr.dtype!=np.dtype("<f4") or arr.shape!=(layers,page.rows,width):
                raise ValueError("wrong physical QSA projection geometry")
            sources[page.index]=arr
        tail.append(arr[:,span.first:span.first+span.count])
    raw=np.concatenate(tail,axis=1)
    if not np.isfinite(raw).all():
        raise ValueError("nonfinite addressed QSA tail")
    return depot.put_bytes(raw.tobytes(order="C"))


def stage_revision(depot,layout,page_catalog,recurrent,prefix,model,revision,*,ratio,layers,width):
    """Seal the exact reachable spans, state, and canonical token identity."""
    if (not isinstance(layout,Layout) or len(layout)!=len(prefix.ids)
            or any(type(n) is not int or n<1 for n in (ratio,layers,width))):
        raise ValueError("invalid native Wiki revision layout")
    reachable={s.artifact for s in layout.spans}
    if not reachable.issubset(page_catalog):
        raise ValueError("addressed Wiki revision references a missing native page")
    pages={key:page_catalog[key] for key in reachable}
    if Layout.from_manifest(layout.manifest(),{k:v.rows for k,v in pages.items()})!=layout:
        raise ValueError("invalid physical Wiki ranges")
    tail=_raw_tail(depot,layout,pages,ratio,layers,width)
    return depot.seal(ModelImage(layout,pages,recurrent,prefix.sha,model,revision,tail))
