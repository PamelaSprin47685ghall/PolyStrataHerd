"""Private, ordered native control exchanges for addressed Wiki images."""
import queue
from threading import Event

from .loop import ProtocolError


def _control(engine, command, expected, rows):
    with engine._exclusive_control():
        try:
            with engine.wlock:
                engine.proc.stdin.write(command+"\n")
                engine.proc.stdin.flush()
            line=engine.lines.get(timeout=60)
        except (OSError,ValueError,queue.Empty) as exc:
            engine.end_for_restart()
            raise ProtocolError("native Wiki control did not respond") from exc
    p=line.split() if isinstance(line,str) else []
    if len(p)!=3 or p[:2]!=[expected,str(rows)] or not p[2].isdigit():
        engine.end_for_restart()
        raise ProtocolError("native engine rejected the Wiki image operation")
    return int(p[2])


def import_image(engine,ids):
    if not ids or any(type(i) is not int or i<0 for i in ids):
        raise ProtocolError("invalid native image prefix")
    return _control(engine,"WIKI_IMPORT_IMAGE "+",".join(map(str,ids)),
                    "WIKI_IMAGE_IMPORTED",len(ids))


def prefill_suffix(engine,base,receipt):
    """Evolve state from the imported image, refusing accidental full replay."""
    if len(receipt)<=len(base) or tuple(receipt[:len(base)])!=tuple(base):
        raise ProtocolError("maintenance receipt does not extend the imported prefix")
    cancel=Event()
    for token in engine.generate(list(receipt),0,{},cancel,prefill_only=True):
        if token is not None:
            cancel.set()
            raise ProtocolError("maintenance prefill generated an unexpected token")
    if (engine.last.get("finish")!="stop" or engine.last.get("generated")!=0
            or engine.last.get("reused")!=len(base)
            or engine.last.get("prompt_read")!=len(receipt)-len(base)):
        raise ProtocolError("native engine did not reuse the full base image")


def _exact_export(engine,command,event,units,path):
    size=_control(engine,command,event,units)
    if size<=0 or path.stat().st_size!=size:
        raise ProtocolError("native Wiki export sizes do not match")
    return size


def export_state(engine,at,state):
    """Snapshot the state after the real maintenance, before any local repair."""
    if type(at) is not int or at<1:
        raise ProtocolError("invalid native Wiki state position")
    return _exact_export(engine,"WIKI_EXPORT_STATE 1","WIKI_STATE_EXPORTED",at,state)


def export_rows(engine,count,rows):
    if type(count) is not int or count<1:
        raise ProtocolError("invalid maintenance export range")
    size=_exact_export(engine,"WIKI_EXPORT_ROWS 1","WIKI_EXPORTED",count,rows)
    if size%count:
        raise ProtocolError("native Wiki row size is not integral")
    return size//count
