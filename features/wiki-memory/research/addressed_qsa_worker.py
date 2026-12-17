#!/usr/bin/env python3
"""Native addressed diagnostic: CPU index scan, selected memory-mapped KV only."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import math

import numpy as np

from addressed_qsa import AddressedLayer, PhysicalLayer
from packed_qsa_rows import Q8Geometry, encode_q8
from qsa_edit import rotate
from wiki_memory.row_map import Layout, Span

HEAD=struct.Struct("<12I3f")
LIVE=hashlib.sha256(b"private transient Wiki query rows").hexdigest()


def old_planes(path,raw,g,layer):
    count=len(raw)
    stride=2*(g.kv_width+2*g.scale_width)
    start=layer*count*stride
    def read(dtype,width):
        nonlocal start
        r=np.memmap(path,mode="r",dtype=dtype,offset=start,shape=(count,width))
        start+=r.nbytes
        return r
    return PhysicalLayer(read("i1",g.kv_width),read("<f2",g.scale_width),
                         read("i1",g.kv_width),read("<f2",g.scale_width),raw)


def run(directory,projected,readout,cache=None):
    meta=json.loads((directory/"addressed.json").read_text())
    with projected.open("rb") as f:
        magic,layer,pos,n,d,nh,nk,rot,ratio,ih,iw,budget,theta,scale,eps=HEAD.unpack(f.read(HEAD.size))
        if (magic!=0x31445157 or layer not in range(3,40,4) or not 1<=n<=128 or
                (d,nh,nk,rot,ratio,iw,budget)!=(256,16,2,64,4,128,512) or not 1<=ih<=256 or
                not np.isfinite(eps) or eps<=0 or not np.isfinite(scale) or scale<=0):
            raise ValueError(f"unsupported addressed geometry {layer,pos,n,d,nh,nk,rot,ratio,ih,iw,budget}")
        def take(*shape):
            size=math.prod(shape)*4
            data=f.read(size)
            if len(data)!=size:
                raise ValueError("truncated addressed projection capture")
            return np.frombuffer(data,"<f4").reshape(*shape)
        q,k,v=take(n,nh,d),take(n,nk,d),take(n,nk,d)
        iq,raw,mnorm=take(n,ih,iw),take(n,iw),take(iw)
        if f.read(1):
            raise ValueError("extra addressed projection bytes")
    g=Q8Geometry(10,nk,d,10,iw,rot,ratio,theta)
    li=layer//4
    # New mutable snapshots may reference any number of immutable donor
    # artifacts. Retain the original diagnostic manifest shape for replay.
    specs=meta.get("pages")
    if specs is None:
        specs={meta["physical_id"]:{"native_rows":meta["native_rows"],"qsa_raw":meta["qsa_raw"]}}
    # Mmap only. Blocks use the compact raw index; actual K/V reads are
    # authorized by the shortlist, never by the logical row index alone.
    fingerprint=(g,mnorm.tobytes(),eps)
    cached=cache.get(layer) if cache is not None else None
    if cached is None:
        old={}
        for source,spec in specs.items():
            raw_old=np.load(spec["qsa_raw"],mmap_mode="r",allow_pickle=False)[li]
            old[source]=old_planes(Path(spec["native_rows"]),raw_old,g,li)
        layout=Layout.from_manifest(meta["layout"],{d:len(p.raw_index) for d,p in old.items()})
        cached_index=()
        if cache is not None:
            # Cache complete, guaranteed unchanged prefix blocks only.
            # The final incomplete group is always rebuilt with live rows.
            # Bound memory per layer even when the corpus has millions of KV rows.
            keep=min(len(layout)//ratio,(16<<20)//(iw*8))
            cached_index=tuple(AddressedLayer(layout,old,g).index(mnorm,eps=eps,visible=keep*ratio))
            cache[layer]=(fingerprint,old,layout,cached_index)
    else:
        identity,old,layout,cached_index=cached
        if identity!=fingerprint:
            raise ValueError("addressed daemon observed different model projections in one image")
    base=len(layout)
    local=meta.get("resident_prefix_tokens",base)
    if (base!=meta["prefix_tokens"] or not 1<=local<=base or
            (base-local)%ratio or not local<=pos or pos+n-local>512):
        raise ValueError("invalid addressed query position")
    shift=base-local
    pos+=shift
    if shift:
        # Keep recurrent/PLE positions in the small native working window.
        # Apply the original RoPE coordinates to current Q/K and index Q
        # before comparing them to global paged keys.
        def rephase(x):
            width=x.shape[-1]
            return rotate(x.reshape(-1,width),np.full(x.size//width,shift,dtype=np.int64),
                          n_rot=rot,theta_scale=theta).reshape(x.shape)
        q,k,iq=map(rephase,(q,k,iq))
    path=directory/f"live-{layer}.npz"
    arrays=[k,v,raw]
    if pos!=base:
        with np.load(path,allow_pickle=False) as history:
            prev=[history[x] for x in ("k","v","raw")]
            if len(prev[0])!=pos-base:
                raise ValueError("addressed query positions are not contiguous")
        arrays=[np.concatenate((a,b),axis=0) for a,b in zip(prev,arrays,strict=True)]
    np.savez(path,k=arrays[0],v=arrays[1],raw=arrays[2])
    live=len(arrays[0])
    def codes(x):
        c,s=encode_q8(x.reshape(live,g.scale_width,32))
        return c.reshape(live,g.kv_width),s
    kc,ks=codes(arrays[0]); vc,vs=codes(arrays[1])
    if LIVE in old:
        raise ValueError("the transient address must not be a persistent artifact")
    pages={**old,LIVE:PhysicalLayer(kc,ks,vc,vs,arrays[2])}
    layout=Layout((*layout.spans,Span(LIVE,0,live,base)))
    provider=AddressedLayer(layout,pages,g)
    groups=nh//nk
    out=np.empty_like(q)
    traces=[]
    for j in range(n):
        visible=pos+j+1
        selected,(keys,values,physical)=provider.shortlist(iq[j],mnorm,visible=visible,
                                                           eps=eps,top_blocks=budget,head=cached_index)
        # No (rows x query_heads x dim) copy: multiple query heads
        # share the same K/V heads in native grouped-query attention.
        scores=np.einsum("rkd,khd->rkh",keys,q[j].reshape(nk,groups,d))*scale
        weights=np.exp(scores-scores.max(axis=0))
        read=np.einsum("rkh,rkd->khd",weights,values)/weights.sum(axis=0)[:,:,None]
        out[j]=read.reshape(nh,d)
        facts=[meta[tag] for tag in ("edited","retained")]
        traces.append({"layer":layer,"position":visible-1,"blocks":visible//ratio,
                      "selected_rows":len(selected),"kv_payload_bytes":len(physical)*2*(g.kv_width+2*g.scale_width),
                      "physical_rows_by_fact":[[physical[selected.index(i)] for i in range(*span) if i in selected]
                                              for span in facts]})
    with readout.open("xb") as f:
        f.write(out.astype("<f4").tobytes())
    with (directory/"lookup.jsonl").open("a") as f:
        f.writelines(json.dumps(t)+"\n" for t in traces)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
