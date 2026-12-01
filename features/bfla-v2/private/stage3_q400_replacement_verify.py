"""Offline verifier for the distinct V2 arm; no launch or attestation fabrication."""
import array
import math
from pathlib import Path
import sys

from stage3_q400_heads_v2 import check
from stage3_q400_process_binding import exact_wait
from stage3_q400_same_run import is_pin, sha
from stage3_q400_support_audit import transcript_layout
from stage3_q400_validate import records, verify_logs

LOGITS_BYTES = 32778240
CELLS = 248320
ROWS = 33
EXTENT = CELLS * 4
BASELINE_SHA = "30d6bc73cd4ff7a91183926f24c364c828255f326b1584c6a71821ba358b7d4b"
BASELINE_LOG = "725ad59648b72c7cbf2da1e3f699a386642393e123b8201929580ef39e2bd6d9"
BASELINE_HEADS = "94736df3f18f80e052612f635c43e497fd00394b2bac13cc11cb79743f2a26f3"
CONTROL_LOG = "65c226fbb875fd95ec655bcc5950f7cf54a0211f27c1106f83f28ac3ba976ac3"


def baseline(root):
    """Require frozen verified observer parity bytes AND its independent sidecar."""
    root = Path(root)
    blocks=[]
    for n,size in (("observer.logits.bin", LOGITS_BYTES),("observer.log",1<<20),("observer.heads.json",16384)):
        with (root/n).open("rb") as f:
            blocks.append(f.read(size+1))
        if len(blocks[-1])>size:
            raise ValueError("oversize frozen baseline")
    if len(blocks[0]) != LOGITS_BYTES or tuple(map(sha,blocks)) != (BASELINE_SHA,BASELINE_LOG,BASELINE_HEADS):
        raise ValueError("wrong approved original observer evidence")
    log = blocks[1].decode("ascii")
    check(blocks[2].decode("ascii"),log)
    return blocks[0],log


def row_diffs(reference, actual):
    if (len(reference) != LOGITS_BYTES or len(actual) != LOGITS_BYTES or
            array.array("f").itemsize != 4 or ROWS*EXTENT != LOGITS_BYTES):
        raise ValueError("bad exact 33-row extent")
    rows = []
    for i in range(ROWS):
        a,b = reference[i*EXTENT:(i+1)*EXTENT],actual[i*EXTENT:(i+1)*EXTENT]
        x,y = array.array("f"),array.array("f")
        x.frombytes(a); y.frombytes(b)
        if sys.byteorder != "little":
            x.byteswap(); y.byteswap()
        if not all(map(math.isfinite,x)) or not all(map(math.isfinite,y)):
            raise ValueError("nonfinite baseline or replacement logits")
        ds = [abs(u-v) for u,v in zip(x,y)] if a != b else None
        rows.append(dict(row=i, baseline_sha256=sha(a), actual_sha256=sha(b),
            byte_equal=a==b, numerically_changed=sum(v!=0 for v in ds) if ds else 0,
            max_abs=max(ds) if ds else 0.0, rms=math.sqrt(math.fsum(v*v for v in ds)/CELLS) if ds else 0.0))
    return rows


def scratch_witness(raw):
    """Independently compare the observed D2H bytes, not producer checksums."""
    tile_bytes, row_bytes, offset = 2 << 20, 16 << 10, 256 << 10
    if len(raw)!=2*tile_bytes:
        raise ValueError("wrong 4 MiB scratch witness extent")
    stock, scratch = raw[:tile_bytes], raw[tile_bytes:]
    edge=offset+row_bytes
    if stock[:offset]!=scratch[:offset] or stock[edge:]!=scratch[edge:]:
        raise ValueError("scratch isolation failure outside q400 row")
    def finite_row(row):
        out=array.array("f")
        out.frombytes(row)
        if sys.byteorder!="little":
            out.byteswap()
        if len(out)!=4096 or not all(map(math.isfinite,out)):
            raise ValueError("nonfinite or incomplete observed gated q400 row")
        return out
    a,b=stock[offset:edge],scratch[offset:edge]
    x,y=finite_row(a),finite_row(b)
    return dict(untouched_stock_rows_byte_equal=127, stock_gated_q400_sha256=sha(a),
                scratch_gated_q400_sha256=sha(b), numerically_changed=sum(u!=v for u,v in zip(x,y)),
                bounded_witness_sha256=sha(raw), scope="same-stream D2H snapshots before original WO")


def verify(*, reference, baseline_log, control, actual, log, sidecar, scratch, expected_pid, waited_pid, raw_status):
    """PID/status are independent real supervisor observations, never inferred from files."""
    if exact_wait(expected_pid=expected_pid,waited_pid=waited_pid,raw_status=raw_status) != {"kind":"exited","code":0}:
        raise ValueError("replacement did not exit normally with exact independently waited PID")
    if sha(reference)!=BASELINE_SHA or sha(baseline_log.encode("ascii"))!=BASELINE_LOG or sha(control)!=CONTROL_LOG:
        raise ValueError("wrong frozen baseline or scoped legacy control")
    if len(log)>1<<20 or len(sidecar)>16384:
        raise ValueError("unbounded replacement artifacts")
    log=log.decode("ascii")
    verify_logs(log,control.decode("ascii"))
    if log.count("BFLA_Q400_REPLACEMENT")!=1:
        raise ValueError("duplicate or noncanonical WO marker")
    replacement=records(log,"BFLA_Q400_REPLACEMENT",1)[0]
    digest=replacement.pop("kept_le_f32_sha",None)
    if (not is_pin(digest) or replacement!={"projected":"1","row":"16","offset_f32":"65536"} or
            not log.index("BFLA_Q400_READY ")<log.index("BFLA_Q400_REPLACEMENT ")<
                log.index("BFLA_Q400_OBS ")<log.index("BFLA_Q400_DONE ")):
        raise ValueError("incorrect single accepted replacement/kept intermediate receipt")
    result=check(sidecar.decode("ascii"),log,replacement=True)
    if transcript_layout(log,observer=True)!=transcript_layout(baseline_log,observer=True):
        raise ValueError("frozen q400 kept/omitted support changed")
    isolated=scratch_witness(scratch)
    return dict(scratch=isolated, rows=row_diffs(reference,actual), logits_sha256=sha(actual), baseline_logits_sha256=BASELINE_SHA,
                sidecar_sha256=sha(sidecar), head_count=len(result["heads"]),
                scoped_producer_kept_le_f32_sha256=digest,
                intermediate_scope="pinned producer claim, not independent device readback",
                native_replacement_claim="one accepted private q400 WO edge",
                strict_same_run_binding="not-satisfied-legacy-raw-only")
