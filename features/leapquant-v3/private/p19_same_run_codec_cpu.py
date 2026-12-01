"""Fixed rank-2 CPU-only one-row prediction from the sealed native p19 loan."""
from contextlib import ExitStack
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import p19_same_run_admission as scene
import projected_source_run as stock
import replay_receipt as io

SOURCE = scene.H / "leap-p19-same-run-actual.bhe4_vmr"
CODEC = scene.H / "leap-p19-codec-cpu.7dxiqr/leap-p19-cpu-codec"
SOURCE_SHA = "adbf882549221eeeb2d3c51658a6306b4a29b31cc9088e6200838f64abf36f92"
SOURCE_MANIFEST_SHA = "4cdcc3f989227f603c96af383714328d07191b30b9522860accf8a238a906df3"
CODEC_SHA = "f334b444bcfc504e0d2d828a0ff20aa068ddc9b417d62e32671b9d6c6cfbb099"
DONE = b"LEAP_P19_CODEC_CPU_DONE rank=2 smooth_rows=1 cells=524288"
C, D, H, K = 8192, 128, 32, 16
EPS = struct.unpack("<f", bytes.fromhex("bd378635"))[0]


def floats(raw, start, n):
    return struct.unpack_from(f"<{n}f", raw, start)


def stats(a, b):
    delta = tuple(abs(x - y) for x, y in zip(a, b, strict=True))
    return {"max": max(delta), "rms": math.sqrt(math.fsum(x*x for x in delta)/len(delta))}


def sigmoid(x):
    if x < 0:
        z = math.exp(x)
        return z/(1+z)
    return 1/(1+math.exp(-x))


def silu(x):
    return x*sigmoid(x)


def dot(a, b):
    return math.fsum(x*y for x,y in zip(a,b))


def predict(native, decoded):
    past = floats(native, 0, C*3)
    original = floats(native, scene.PAST, H*D*D)
    changed = floats(decoded, 0, H*D*D)
    cursor = scene.PAIR
    operands = []
    for width in (C, H*D, H, H, 4*C, H, H, D):
        operands.append(floats(native, cursor, width))
        cursor += 4*width
    x,z,alpha,beta,conv,dt,a,norm = operands
    actual_state = floats(native, cursor+scene.PAST, H*D*D)
    actual_row = floats(native, cursor+scene.PAIR, H*D)
    qkv = [silu(math.fsum([past[3*i+j]*conv[4*i+j] for j in range(3)]+[x[i]*conv[4*i+3]]))
           for i in range(C)]
    q, k = [], []
    for head in range(K):
        u=qkv[head*D:(head+1)*D]
        v=qkv[(K+head)*D:(K+head+1)*D]
        qs=math.sqrt(dot(u,u)+EPS)*math.sqrt(D)
        ks=math.sqrt(dot(v,v)+EPS)
        q.append([p/qs for p in u]); k.append([p/ks for p in v])
    y0, y1 = [], []
    precision, effect, identity = 0., 0., 0.
    for h in range(H):
        qq, kk = q[h % K], k[h % K]
        gate = alpha[h]+dt[h]
        decay=math.exp((gate if gate>20 else math.log1p(math.exp(gate)))*a[h])
        share=sigmoid(beta[h])
        u0, u1 = [], []
        for j in range(D):
            offset=(h*D+j)*D
            c0=original[offset:offset+D]; c1=changed[offset:offset+D]
            v=qkv[2*K*D+h*D+j]
            # Compute each dot once, outside its 128-element update.
            g0=share*(v-decay*dot(c0,kk)); g1=share*(v-decay*dot(c1,kk))
            t0=[decay*s+ki*g0 for s,ki in zip(c0,kk)]
            t1=[decay*s+ki*g1 for s,ki in zip(c1,kk)]
            precision=max(precision,max(abs(p-r) for p,r in zip(t0,actual_state[offset:offset+D])))
            effect=max(effect,max(abs(p-r) for p,r in zip(t1,t0)))
            err=[b-a for a,b in zip(c0,c1)]
            kerr=share*dot(kk,err)
            identity=max(identity,max(abs((b-a)-decay*(e-ki*kerr))
                        for a,b,e,ki in zip(t0,t1,err,kk)))
            u0.append(dot(t0,qq)); u1.append(dot(t1,qq))
        for y,u in ((y0,u0),(y1,u1)):
            scale=math.sqrt(dot(u,u)/D+EPS)
            y.extend(u[j]/scale*norm[j]*silu(z[h*D+j]) for j in range(D))
    if not all(math.isfinite(v) for v in (*y0,*y1,precision,effect,identity)):
        raise ValueError("unexpected nonfinite prediction")
    return y0,y1, {
        "scope":"actual_same_partition_cpu_math_prediction_not_observed_codec_hardware",
        "format":"rank2_row_smoothed_B.s_only", "p19_matrix_delta":stats(original,changed),
        "predicted_first_row_delta":stats(y0,y1), "cpu_exact_row_vs_native":stats(y0,actual_row),
        "p20_matrix_predicted_max_delta":effect, "cpu_exact_p20_matrix_vs_native_max":precision,
        "column_perturbation_identity_max_abs_residual":identity,
    }


def stage():
    scene.pinned(SOURCE/"manifest.json",1<<20,SOURCE_MANIFEST_SHA)
    raw=scene.pinned(SOURCE/"actual.bin",scene.TOTAL,SOURCE_SHA)
    if len(raw)!=scene.TOTAL:
        raise ValueError("wrong actual native receipt extent")
    native=raw[:scene.NATIVE]
    target=Path(tempfile.mkdtemp(prefix="leap-p19-same-run-codec-cpu.",dir=scene.H))
    print(target,flush=True)
    (target/"p19.past.f32").write_bytes(native[:scene.PAST])
    start=target/"p19.matrix.f32"
    start.write_bytes(native[scene.PAST:scene.PAIR])
    decoded=target/"p19.rank2.matrix.f32"
    with ExitStack() as stack:
        codec,_=stock.digest_open(stack,CODEC,1<<20,CODEC_SHA,executable=True)
        result=subprocess.run([f"/proc/self/fd/{codec.fileno()}",str(start),str(decoded)],
            pass_fds=(codec.fileno(),),capture_output=True,check=False,timeout=30,
            env={"PATH":"/usr/bin:/bin","LC_ALL":"C"})
        (target/"codec.stdout").write_bytes(result.stdout)
        (target/"codec.stderr").write_bytes(result.stderr)
        (target/"codec.exit").write_text(f"{result.returncode}\n",encoding="ascii")
        if result.returncode!=0 or result.stderr or result.stdout.splitlines()[-1:]!=[DONE]:
            raise ValueError("CPU codec rejected private p19 fixture; do not retry")
    variant=io.whole(decoded,scene.MATRIX)
    if len(variant)!=scene.MATRIX:
        raise ValueError("wrong decoded matrix extent")
    exact,predicted,report=predict(native,variant)
    (target/"row-pair.f64").write_bytes(struct.pack(f"<{2*H*D}d",*exact,*predicted))
    report.update({"actual_receipt_sha256":SOURCE_SHA, "codec_image_sha256":CODEC_SHA,
                   "decoded_sha256":io.sha(variant), "unchanged_past_sha256":io.sha(native[:scene.PAST])})
    (target/"prediction.json").write_text(json.dumps(report,sort_keys=True)+"\n",encoding="ascii")
    pins={p.name:io.sha(io.whole(p,scene.MATRIX)) for p in target.iterdir()}
    (target/"manifest.json").write_text(json.dumps(pins,sort_keys=True)+"\n",encoding="ascii")
    print(json.dumps(report,sort_keys=True))


if __name__=="__main__":
    if len(sys.argv)!=1:
        sys.exit("fixed no-argument CPU fixture")
    stage()
