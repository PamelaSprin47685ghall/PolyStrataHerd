"""Read only selected K/V rows using a logical Wiki layout."""
from dataclasses import dataclass
import numpy as np

from packed_qsa_rows import decode_q8
from qsa_edit import index_rows, rotate
from global_qsa import IndexShard, select


@dataclass(frozen=True)
class PhysicalLayer:
    key_codes: np.ndarray
    key_scales: np.ndarray
    value_codes: np.ndarray
    value_scales: np.ndarray
    raw_index: np.ndarray


class AddressedLayer:
    def __init__(self,layout,pages,geometry):
        self.layout=layout
        self.pages=pages
        self.geometry=geometry
        if set(pages)!={s.artifact for s in layout.spans}:
            raise ValueError("mapped Wiki physical pages differ from reachable layout")
        g=geometry
        for p in pages.values():
            n=len(p.raw_index)
            if (p.raw_index.shape!=(n,g.index_dim)
                    or p.key_codes.shape!=p.value_codes.shape
                    or p.key_codes.shape!=(n,g.kv_width)
                    or p.key_scales.shape!=p.value_scales.shape
                    or p.key_scales.shape!=(n,g.scale_width)):
                raise ValueError("mapped Wiki physical layer geometry")
        if any(s.first+s.count>len(pages[s.artifact].raw_index) for s in layout.spans):
            raise ValueError("mapped Wiki physical span outside page")

    def index(self,norm,*,eps,visible,chunk_blocks=1024):
        """Scan compact raw QSA index projection chunks, not K/V rows."""
        g=self.geometry
        if not 0<=visible<=len(self.layout) or chunk_blocks<1:
            raise ValueError("invalid addressed QSA window")
        step=chunk_blocks*g.ratio
        complete=visible//g.ratio*g.ratio
        for lo in range(0,complete,step):
            hi=min(complete,lo+step)
            pieces=[self.pages[span.artifact].raw_index[span.first:span.first+span.count]
                    for span in self.layout.between(lo,hi)]
            keys=np.concatenate(pieces,axis=0)
            pool=index_rows(keys,norm,ratio=g.ratio,eps=eps,n_rot=g.rotary_dims,
                            theta_scale=g.theta_scale,start=lo).pooled
            yield IndexShard(lo//g.ratio,pool)

    def read_rows(self,positions):
        """Gather and remap selected physical rows; never stage an entire slab."""
        g=self.geometry
        positions=tuple(positions)
        if tuple(sorted(set(positions)))!=positions:
            raise ValueError("native selected rows must be sorted and unique")
        keys=[]; values=[]; physical=[]
        for i in positions:
            art,row,delta=self.layout.locate(i)
            p=self.pages[art]
            key=decode_q8(p.key_codes[row],p.key_scales[row]).reshape(g.kv_heads,g.head_dim)
            val=decode_q8(p.value_codes[row],p.value_scales[row]).reshape(g.kv_heads,g.head_dim)
            keys.append(rotate(key,np.full(g.kv_heads,delta,dtype=np.int64),
                               n_rot=g.rotary_dims,theta_scale=g.theta_scale))
            values.append(val)
            physical.append((art,row))
        shape=(len(positions),g.kv_heads,g.head_dim)
        return np.asarray(keys).reshape(shape),np.asarray(values).reshape(shape),tuple(physical)

    def shortlist(self,index_query,norm,*,visible,eps,top_blocks,chunk_blocks=1024):
        g=self.geometry
        # The shard iterator is ordered, and remains lazy; only the selected
        # block heap and current compact index chunk are retained.
        rows=select(index_query,self.index(norm,eps=eps,visible=visible,chunk_blocks=chunk_blocks),
                    visible_rows=visible,ratio=g.ratio,top_blocks=top_blocks,chunk=chunk_blocks,
                    ordered=True)
        return rows,self.read_rows(rows)
