"""Layerwise circular GDN reference using unmodified Qwen projections.

The boundary state is solved directly from the mean of cyclic operators.
Each page reads from that same solved state. The retained state is the
equilibrium, never the transient state of the last processed page.
"""
from dataclasses import dataclass
import hashlib

import numpy as np

from gdn_groups import average_rotations, page, solve_affine


def sigmoid(x):
    return np.exp(-np.logaddexp(0, -x))


def circular_conv_silu(x, w, *, rows=128):
    """Four tap passes in native order without full-size rolled arrays."""
    n, width = x.shape
    y = np.empty_like(x)
    work = np.empty((min(n, rows), width), dtype=x.dtype)
    for lo in range(0, n, rows):
        hi = min(n, lo + rows)
        dest, tap = y[lo:hi], work[:hi-lo]
        dest.fill(0)
        positions = np.arange(lo, hi)
        for i in range(4):
            np.multiply(x[(positions - (3-i)) % n], w[:, i], out=tap)
            np.add(dest, tap, out=dest)
        np.negative(dest, out=tap)
        np.logaddexp(0, tap, out=tap)
        np.negative(tap, out=tap)
        np.exp(tap, out=tap)
        np.multiply(dest, tap, out=dest)
    return y


def project(conv_input, conv_weight, alpha, beta, dt, decay_weight, *, dim, key_heads, eps):
    """Circular conv4/SiLU, native Q/K normalization and native sigmoid gates."""
    x,w,a,b,dt,decay_weight = [np.asarray(t,dtype=np.float64) for t in
                                (conv_input,conv_weight,alpha,beta,dt,decay_weight)]
    if (type(dim) is not int or dim < 1 or type(key_heads) is not int or key_heads < 1
            or a.ndim != 2 or not all(a.shape) or b.shape != a.shape
            or dt.shape != a.shape[1:] or decay_weight.shape != dt.shape
            or not np.isfinite(eps) or eps <= 0):
        raise ValueError("invalid native GDN geometry")
    n, vheads = a.shape
    if (vheads < key_heads or vheads % key_heads or x.shape != (n,(2*key_heads+vheads)*dim)
            or w.shape != (x.shape[1],4)
            or not all(np.isfinite(t).all() for t in (x,w,a,b,dt,decay_weight))
            or np.any(decay_weight >= 0)):
        raise ValueError("invalid native GDN raw projections")
    y = circular_conv_silu(x, w)
    q = y[:,:key_heads*dim].reshape(n,key_heads,dim)
    k = y[:,key_heads*dim:2*key_heads*dim].reshape(n,key_heads,dim)
    v = y[:,2*key_heads*dim:].reshape(n,vheads,dim)
    def norm(z):
        return z / np.sqrt(np.sum(z*z,axis=-1,keepdims=True)+eps)
    return norm(q)/np.sqrt(dim),norm(k),v,np.exp(np.logaddexp(0,a+dt)*decay_weight),sigmoid(b)


@dataclass(frozen=True)
class Layer:
    state: np.ndarray
    readout: np.ndarray | None
    residual: float


def origin(keys):
    """Booth's algorithm for the least representative of a cyclic sequence."""
    n=len(keys)
    i,j,k=0,1,0
    while i<n and j<n and k<n:
        a,b=keys[(i+k)%n],keys[(j+k)%n]
        if a==b:
            k+=1
            continue
        if a>b:
            i+=k+1
            if i==j:
                i+=1
        else:
            j+=k+1
            if j==i:
                j+=1
        k=0
    return min(i,j)


def initialize(projected, page_lengths, *, readout=True):
    q,k,v,decay,beta = projected
    page_lengths = tuple(page_lengths)
    if (not page_lengths or any(type(n) is not int or n <= 0 for n in page_lengths)
            or sum(page_lengths) != len(q) or q.shape != k.shape
            or not np.isfinite(q).all()):
        raise ValueError("pages must partition the projected cycle")
    bounds = np.cumsum((0,*page_lengths))
    cycles=[page(k[lo:hi],v[lo:hi],decay[lo:hi],beta[lo:hi])
            for lo,hi in zip(bounds[:-1],bounds[1:],strict=True)]
    # The average is rotation invariant algebraically but prefix/suffix
    # association changes with the input start. Use the same parenthesization
    # for equal cyclic inputs so the native f32 state is identical as well.
    signatures=[]
    for lo,hi in zip(bounds[:-1],bounds[1:],strict=True):
        h=hashlib.sha256()
        for projections in (k,v,decay,beta):
            h.update(np.asarray(projections[lo:hi],dtype="<f8",order="C").tobytes())
        signatures.append(h.digest())
    root=origin(signatures)
    cycles=cycles[root:]+cycles[:root]
    avg = average_rotations(cycles)
    state = solve_affine(avg)
    residual = float(np.max(np.abs(avg.linear @ state + avg.bias-state)))
    if not readout:
        return Layer(state,None,residual)
    mapping = np.arange(v.shape[1]) % k.shape[1]
    result = np.empty_like(v,dtype=np.float64)
    for lo,hi in zip(bounds[:-1],bounds[1:],strict=True):
        reading = state
        for i in range(lo,hi):
            key = k[i,mapping]
            query = q[i,mapping]
            scaled = reading*decay[i,:,None,None]
            error = v[i] - (key[:,None,:] @ scaled)[:,0]
            reading = scaled + (key*beta[i,:,None])[:,:,None]*error[:,None,:]
            result[i] = (query[:,None,:] @ reading)[:,0]
    return Layer(state,result,residual)
