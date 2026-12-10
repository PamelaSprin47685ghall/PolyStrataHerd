#!/usr/bin/env python3
"""Private single-engine addressed reader. No public socket or network use."""
from pathlib import Path
import os
import socket
import struct
import sys
import traceback

from addressed_qsa_worker import run


def recv_exact(conn,n):
    out=bytearray()
    while len(out)<n:
        chunk=conn.recv(n-len(out))
        if not chunk:
            raise ConnectionError("short addressed QSA request")
        out.extend(chunk)
    return bytes(out)


def serve(base):
    base=base.resolve(strict=True)
    path=base/"reader.sock"
    os.umask(0o077)
    cache={}
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as listener:
        listener.bind(str(path))
        listener.listen(1)
        while True:
            conn,_=listener.accept()
            with conn:
                conn.settimeout(120)
                try:
                    a,b=struct.unpack("<II",recv_exact(conn,8))
                    if not (0<a<=4096 and 0<b<=4096):
                        raise ValueError("invalid attention request lengths")
                    src=Path(os.fsdecode(recv_exact(conn,a)))
                    dst=Path(os.fsdecode(recv_exact(conn,b)))
                    if (src.parent!=base or dst.parent!=base or
                            not src.name.startswith("query-") or dst!=src.with_suffix(".readout")):
                        raise ValueError("bad addressed reader file references")
                    run(base,src,dst,cache=cache)
                    conn.sendall(b"1")
                except Exception:
                    traceback.print_exc(file=sys.stderr)
                    try:
                        conn.sendall(b"0")
                    except OSError:
                        pass


if __name__=="__main__":
    serve(Path(sys.argv[1]))
