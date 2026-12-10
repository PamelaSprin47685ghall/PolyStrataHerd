"""Start the actual addressed launcher from an empty DB; create and recall a fact."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from wiki_memory.store import Store


def smoke(args):
    p=args.out.resolve()
    if args.resume:
        if not (p/"wiki.sqlite").is_file():
            raise ValueError("the control requires a previously published fixture")
    else:
        p.mkdir(mode=0o700,parents=True,exist_ok=False)
    secret="synthetic-wiki-cyclic-bootstrap"
    mapping={hashlib.sha256(secret.encode()).hexdigest():"smoke"}
    if args.resume:
        assert json.loads((p/"keys.json").read_text())==mapping
    else:
        (p/"keys.json").write_text(json.dumps(mapping))
    db=p/"wiki.sqlite"
    with socket.socket() as test:
        test.bind(("127.0.0.1",0))
        port=test.getsockname()[1]
    fixture=Path(__file__).parent.resolve()
    suffix=f"-control-{args.read_context}" if args.resume else ""
    cmd=[sys.executable,"-m","wiki_memory.native_server",
         "--engine",str(args.engine.resolve()),"--weights",str(args.weights.resolve()),
         "--tokenizer",str(args.tokenizer.resolve()),"--db",str(db),"--keys",str(p/"keys.json"),
         "--archives",str(p/"archives"),"--objects",str(p/"objects"),"--port",str(port),
         "--native-reader",str(fixture/"addressed_qsa_daemon.py"),
         "--cyclic-gdn-worker",str(fixture/"cyclic_gdn_worker.py"),
         "--cyclic-qsa-worker",str(fixture/"cyclic_qsa_worker.py"),
         "--require-name-gate","--engine-log",str(p/f"native{suffix}.log"),"--gpu-experts",str(args.gpu_experts),
         "--context","4096","--read-context",str(args.read_context),"--threads","4"]
    auth={"Authorization":"Bearer "+secret,"Content-Type":"application/json"}
    base=f"http://127.0.0.1:{port}/v1"

    @contextmanager
    def server(name):
        with (p/(name+suffix+".log")).open("xb") as stream:
            proc=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT)
            try:
                until=time.monotonic()+300
                while True:
                    try:
                        with urlopen(Request(base+"/models",headers=auth),timeout=1) as response:
                            assert json.load(response)["data"][0]["id"]=="qwen4"
                        break
                    except OSError:
                        if proc.poll() is not None or time.monotonic()>=until:
                            raise RuntimeError("native addressed launcher did not start")
                        time.sleep(.1)
                yield
            finally:
                proc.terminate()
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

    def send(text,result):
        req={"model":"qwen4","messages":[{"role":"user","content":text}],"temperature":0,
             "reasoning_effort":"none","max_completion_tokens":112}
        wire=Request(base+"/chat/completions",data=json.dumps(req).encode(),headers=auth)
        try:
            with urlopen(wire,timeout=1400) as response:
                value=json.load(response)
        except HTTPError as exc:
            with (p/(result+suffix+".http-error.json")).open("xb") as out:
                out.write(exc.read(4096))
            raise
        with (p/(result+suffix+".json")).open("x") as out:
            json.dump(value,out,indent=2)
        return value

    if args.sparse:
        wiki=Store(db)
        wiki.commit("smoke",wiki.read("smoke"),
                    {"Project Alder":"jade-aurora-27",
                     "Project Birch":"violet-river-36",
                     "Archive":"Unrelated archive. "*390})
        ask=("Do not change the Wiki. Give only the current Project Alder and "
             "Project Birch labels, in that order, comma-separated.")
        with server("cold"):
            send(ask,"cold-answer")
        snap=Store(db).read("smoke")
        assert snap.revision==1 and snap.model_image
        with server("fresh"):
            answer=send(ask,"fresh-answer")
        expected="jade-aurora-27, violet-river-36"
        assert answer["choices"][0]["message"]["content"].strip()==expected
        assert Store(db).read("smoke")==snap
        evidence=(p/"native.log").read_text()
        assert evidence.count("wiki cyclic sparse QSA ")==10
        assert evidence.count("wiki cyclic GDN layer=")==30
        print(json.dumps({"revision":snap.revision,"answer":expected,"cyclic_sparse_layers":10}),flush=True)
        return

    if not args.resume:
        with server("cold"):
            send("Please permanently remember this fact with the Wiki create tool: "
                 "a page titled Project Alder with exact body jade-aurora-27. Reply briefly.","create")
    snap=Store(db).read("smoke")
    assert snap.revision==1 and snap.model_image is not None
    assert snap.pages=={"Project Alder":"jade-aurora-27"}
    with server("fresh"):
        answer=send("Do not change the Wiki. Give only the current Project Alder label.","answer")
    out=answer["choices"][0]["message"]
    assert "tool_calls" not in out
    assert out["content"].strip()=="jade-aurora-27"
    assert Store(db).read("smoke")==snap
    print(json.dumps({"revision":snap.revision,"answer":out["content"]}),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("engine","weights","tokenizer","out"):
        cli.add_argument("--"+name,required=True,type=Path)
    cli.add_argument("--sparse",action="store_true")
    cli.add_argument("--gpu-experts",type=int,default=768)
    cli.add_argument("--read-context",type=int,default=256)
    cli.add_argument("--resume",action="store_true",help="read an already created empty-start fixture")
    args=cli.parse_args()
    if args.resume and args.sparse:
        cli.error("--resume is only for the existing create-and-restart fixture")
    smoke(args)
