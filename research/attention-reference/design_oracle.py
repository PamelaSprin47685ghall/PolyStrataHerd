"""Small CPU-only mathematical oracle for the proposed Herd attention stack.
Not an implementation of the papers or the upstream engine. No GPU/model needed.
Run: python3 PolyStrataHerd_design_oracle.py (requires numpy).
"""
import math
import numpy as np

RNG = np.random.default_rng(20261129)


def wht(x, block=16):
    x = np.array(x, dtype=np.float64, copy=True)
    if block < 1 or block & (block - 1) or x.shape[-1] % block:
        raise ValueError('WHT block must be a power of two dividing the last axis')
    y = x.reshape(-1, block)
    step = 1
    while step < block:
        z = y.reshape(-1, block // (2 * step), 2, step)
        a, b = z[:, :, 0, :].copy(), z[:, :, 1, :].copy()
        z[:, :, 0, :] = a + b
        z[:, :, 1, :] = a - b
        step *= 2
    return x / math.sqrt(block)


def encode_s4(x, group=256, scale_dtype=np.float16):
    x = np.asarray(x, np.float64)
    d = x.shape[-1]
    if d % group or d % 2 or not np.all(np.isfinite(x)):
        raise ValueError('invalid row')
    a = x.reshape(*x.shape[:-1], d // group, group)
    scale = np.max(np.abs(a), axis=-1) / 7.
    scale = np.where(scale == 0., 1., scale)
    with np.errstate(over='ignore', under='ignore'):
        stored = scale.astype(scale_dtype)
    if np.any(~np.isfinite(stored)):
        raise ValueError('scale overflow; choose an explicit wider format')
    smallest = np.nextafter(scale_dtype(0), scale_dtype(1), dtype=scale_dtype)
    stored = np.where(stored == 0, smallest, stored).astype(scale_dtype)
    codes = np.rint(a / stored[..., None].astype(np.float64)).clip(-7, 7).astype(np.int8).reshape(x.shape)
    u = codes.astype(np.uint8) & 15
    packed = u[..., ::2] | (u[..., 1::2] << 4)
    return packed, stored


def decode_s4(packed, scale, group=256):
    packed = np.asarray(packed, np.uint8)
    scale = np.asarray(scale)
    if np.any(~np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError('invalid scale')
    u = np.empty((*packed.shape[:-1], 2 * packed.shape[-1]), dtype=np.int8)
    u[..., ::2], u[..., 1::2] = packed & 15, packed >> 4
    u[u >= 8] -= 16
    if np.any(u == -8):
        raise ValueError('reserved -8 code')
    d = u.shape[-1]
    return (u.reshape(*u.shape[:-1], d // group, group).astype(np.float64) * scale[..., None]).reshape(u.shape)


def part(scores, values):
    scores, values = np.asarray(scores, np.float64), np.asarray(values, np.float64)
    good = np.isfinite(scores)
    if not np.any(good):
        return (-np.inf, 0., np.zeros(values.shape[-1]))
    m = np.max(scores[good]); weights = np.exp(scores[good] - m)
    return (m, float(weights.sum()), weights @ values[good])


def merge(a, b):
    ma, la, ua = a; mb, lb, ub = b
    if la == 0: return b
    if lb == 0: return a
    m = max(ma, mb); ca, cb = math.exp(ma-m), math.exp(mb-m)
    return (m, ca*la+cb*lb, ca*ua+cb*ub)


def output(p):
    if not p[1] > 0: raise ValueError('no visible key')
    return p[2] / p[1]


def causal_plan(scores, visible, budget, mandatory):
    ids = set(range(visible)); mandatory = set(mandatory) & ids
    if budget < 0 or visible < 1 or len(scores) < visible:
        raise ValueError('invalid plan')
    if not np.all(np.isfinite(scores[:visible])): raise ValueError('non-finite score')
    budget = min(visible, max(budget, len(mandatory)))
    rest = sorted(ids - mandatory, key=lambda i: (-scores[i], i))
    return sorted(mandatory | set(rest[:budget-len(mandatory)]))


def rope_pairs(x, positions, rot=64, base=1e7):
    """Simplified interleaved text-only RoPE for a domain test; NOT Sage's exact layout."""
    y = np.array(x, dtype=np.float64, copy=True)
    theta = np.asarray(positions)[:, None] * base ** (-np.arange(0, rot, 2)/rot)
    a = y[:, :rot:2].copy(); b = y[:, 1:rot:2].copy()
    y[:, :rot:2] = a*np.cos(theta)-b*np.sin(theta)
    y[:, 1:rot:2] = a*np.sin(theta)+b*np.cos(theta)
    return y


def factor(x, rank):
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    return u[:, :rank], s[:rank, None] * vt[:rank], s


def rec_step(s, alpha, beta, k, v, q):
    minus = alpha*s
    u = beta*(v-minus.T @ k)
    nxt = minus + np.outer(k, u)
    return nxt, u, nxt.T @ q


def materialize(base, updates):
    s = base.copy()
    for a,k,u in updates: s = a*s + np.outer(k,u)
    return s


def readout(base, updates, x):
    # Does not form the full updated matrix, and avoids suffix-prefix division.
    out = np.zeros(base.shape[1]); decay = 1.
    for a,k,u in reversed(updates):
        out += decay * u * np.dot(k, x)
        decay *= a
    return out + decay*(base.T @ x)


def window_step(base, journal, alpha, beta, k, v, q):
    u = beta*(v-readout(base,journal,alpha*k))
    updated = journal + [(alpha,k.copy(),u)]
    return updated, readout(base,updated,q)


def boundary(s, c):
    a,b,_ = factor(s,c)
    residual = s-a@b
    # Illustrative row smoothing, not paper's exact residual quantizer.
    smooth = np.maximum(np.linalg.norm(residual,axis=1), 1e-12)
    r = residual/smooth[:,None]
    scale = max(float(np.max(np.abs(r)))/127, 1e-12)
    q = np.rint(r/scale).clip(-127,127).astype(np.int8)
    return (q,scale,smooth,a,b)


def restore_boundary(b):
    q,s,c,a,v = b
    return c[:,None]*(q.astype(np.float64)*s)+a@v


def run():
    results = []
    def test(name, fn):
        fn(); results.append(name); print('PASS', name)
    def t1():
        x = RNG.normal(size=(11,256)); y = RNG.normal(size=(11,256))
        for h in (16,32,64,128,256):
            np.testing.assert_allclose(wht(wht(x,h),h),x,atol=1e-12,rtol=1e-12)
            np.testing.assert_allclose((wht(x,h)*wht(y,h)).sum(1),(x*y).sum(1),atol=1e-11)
    test('orthogonal WHT and QK invariance', t1)
    def t2():
        for group in (32,64,256):
            x = wht(RNG.normal(size=(4,2,256)))
            x[0,0]=0; x[0,1]*=1e-9
            p,s=encode_s4(x,group)
            y=decode_s4(p,s,group)
            assert p.shape==(4,2,128) and s.shape==(4,2,256//group)
            assert np.all(y[0,0]==0) and np.all(np.isfinite(y))
            expected = np.rint(x.reshape(4,2,256//group,group)/s[...,None]).clip(-7,7)*s[...,None]
            np.testing.assert_array_equal(y,expected.reshape(x.shape))
        p,s=encode_s4(np.array([[ -7.,7.,-1.,0.]]),4,np.float32)
        assert p.tolist()==[[0x79,0x0f]]
        try: decode_s4(np.array([[8]],np.uint8),np.array([[1.]]),2)
        except ValueError: pass
        else: raise AssertionError('reserved code accepted')
        try: encode_s4(np.full((1,256),1e30))
        except ValueError: pass
        else: raise AssertionError('overflow accepted')
    test('S4 codes, scale, zero, tiny and overflow', t2)
    def t3():
        k=RNG.normal(size=(129,256)); v=RNG.normal(size=(129,256)); q=RNG.normal(size=256)
        scores=k@q/16
        native=output(part(scores,v)); rot=output(part(wht(k)@wht(q)/16,wht(v)))
        np.testing.assert_allclose(wht(rot),native,atol=1e-12)
        p,s=encode_s4(wht(k)); kp=decode_s4(p,s)
        np.testing.assert_allclose(kp@wht(q),wht(kp)@q,atol=1e-11)
    test('rotated-domain attention and V inverse',t3)
    def t4():
        for n in (1,2,31,32,33,127,128,129,4095,4096,4097):
            s=RNG.normal(size=n)*60; v=RNG.normal(size=(n,8)); s[1::3]=-np.inf
            p=part(s,v); merged=part(np.empty(0),np.empty((0,8)))
            for i in range(0,n,31): merged=merge(merged,part(s[i:i+31],v[i:i+31]))
            np.testing.assert_allclose(output(p),output(merged),atol=1e-12,rtol=1e-12)
        try: output(part([-np.inf],np.zeros((1,8))))
        except ValueError: pass
        else: raise AssertionError('empty support accepted')
    test('stable split softmax, empty split and boundaries',t4)
    def t5():
        scores=[1.,7.,7.,999.]
        assert causal_plan(scores,3,2,[0])==[0,1]
        assert causal_plan(scores,3,1,[0,2,3])==[0,2]
        assert causal_plan(scores,3,5,[])==[0,1,2]
        q=RNG.normal(size=(7,8));k=RNG.normal(size=(7,8));v=RNG.normal(size=(7,8))
        for i in range(7):
            ids=causal_plan(np.ones(7),i+1,20,[])
            np.testing.assert_allclose(output(part(k[ids]@q[i],v[ids])),output(part(k[:i+1]@q[i],v[:i+1])))
    test('causal support, mandatory union, ties, full support',t5)
    def t6():
        x=RNG.normal(size=(41,3))@RNG.normal(size=(3,32))
        a,b,s=factor(x,3); ids=[9,0,17,2]
        np.testing.assert_allclose(a[ids]@b,x[ids],atol=1e-11)
        for head in range(4): np.testing.assert_allclose(a[ids]@b[:,head*8:(head+1)*8],x[ids,head*8:(head+1)*8],atol=1e-11)
        p=[1024,9,4096,5]; z=RNG.normal(size=(4,256))
        np.testing.assert_allclose(rope_pairs(rope_pairs(z,p),[-i for i in p]),z,atol=1e-12)
        assert set([1,3,5,7]) & set([0,3,4,7]) == {3,7}
    test('SCB shared factor, head slices and logical RoPE position',t6)
    def t7():
        for w in (1,2,8,16,17,32,64):
            s0=RNG.normal(size=(12,10));s=s0.copy();journal=[]
            for i in range(w):
                alpha=(0.,1.,1e-12,0.97)[i%4]; beta=(0.,1.,0.6)[i%3]
                k=RNG.normal(size=12);k/=np.linalg.norm(k);v=RNG.normal(size=10);q=RNG.normal(size=12)
                s,u,o=rec_step(s,alpha,beta,k,v,q)
                journal,ow=window_step(s0,journal,alpha,beta,k,v,q)
                np.testing.assert_allclose(ow,o,atol=1e-11,rtol=1e-11)
                np.testing.assert_allclose(materialize(s0,journal),s,atol=1e-11,rtol=1e-11)
    test('GDN window unroll and rank-one readout, including zero decay',t7)
    def t8():
        s=RNG.normal(size=(16,16));s+=np.outer(RNG.normal(size=16),RNG.normal(size=16))*50
        for c in (0,1,2,4):
            b=boundary(s,c); r=restore_boundary(b)
            assert r.shape==s.shape and np.all(np.isfinite(r))
            scale=b[1]; sm=b[2];err=np.abs(r-s)
            assert np.max(err/(sm[:,None]*scale+1e-30))<0.501
        assert np.allclose(restore_boundary(boundary(np.zeros((16,16)),2)),0.)
    test('compensator residual codec reconstruction bounds',t8)
    def t9():
        # Transactional immutable representation: keep a prefix of pending versions,
        # including a boundary inside a rejected suffix. Tests the contract, not engine hooks.
        W=8; s=RNG.normal(size=(8,8)); base=restore_boundary(boundary(s,1)); j=[]
        inputs=[]
        for i in range(15):
            k=RNG.normal(size=8);k/=np.linalg.norm(k)
            inputs.append((0.93,0.6,k,RNG.normal(size=8),RNG.normal(size=8)))
        def advance(state, data):
            base,j,epoch=state
            j,o=window_step(base,j,*data)
            if len(j)==W: base,j,epoch=restore_boundary(boundary(materialize(base,j),1)),[],epoch+1
            return (base,j,epoch),o
        def run_steps(state, seq):
            versions=[state]; outputs=[]
            for data in seq:
                state,o=advance(state,data); versions.append(state); outputs.append(o)
            return versions,outputs
        initial=(base,j,0); prefix,_=run_steps(initial,inputs[:6]); committed=prefix[-1]
        pending,_=run_steps(committed,inputs[6:12])
        for kept in range(7):
            got=pending[kept]; expected=run_steps(initial,inputs[:6+kept])[0][-1]
            assert got[2]==expected[2] and len(got[1])==len(expected[1])
            np.testing.assert_array_equal(got[0],expected[0]); np.testing.assert_array_equal(materialize(got[0],got[1]),materialize(expected[0],expected[1]))
    test('partial speculative keep across a quantization boundary',t9)
    def t10():
        assert 10*2*2*256*2*262144 == 5*2**30
        assert 10*1088*262144 == 2720*2**20
        assert 10*520*262144 == 1300*2**20
        assert 30*32*128*128*4 == 60*2**20
    test('Sage payload byte arithmetic',t10)
    print(f'{len(results)}/{len(results)} CPU-only reference checks passed; no HIP/engine/model tests executed.')

if __name__=='__main__': run()
