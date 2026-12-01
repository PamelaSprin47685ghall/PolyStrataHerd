"""Stage a private fixed replacement supervisor from the pinned observer supervisor.

Generates source and a separately runnable CPU-only prefix, never launches a child.
"""
import argparse
import hashlib
from pathlib import Path

from stage_q400_replacement_v2 import edit
from stage3_q400_same_run import is_pin

FROZEN = "143ec32780132761a8a4a5ed697d2bd8ca8e109d68239fe8efaa912c4b2f5ba4"


def make(source, stage_name, image_pin, link_pin, profile_pin):
    if hashlib.sha256(source).hexdigest()!=FROZEN:
        raise ValueError("wrong observer supervisor baseline")
    if not all(map(is_pin,(image_pin,link_pin,profile_pin))) or not (
            stage_name.startswith("bfla-q400-replacement-scratch-link.") and
            len(stage_name.rsplit(".",1)[-1])==6 and stage_name.rsplit(".",1)[-1].isascii() and
            stage_name.rsplit(".",1)[-1].isalnum()):
        raise ValueError("wrong fixed replacement binding")
    return edit(source.decode("ascii"),
        ("from stage3_q400_validate import verify_logs,verify_logits",
         "from stage3_q400_replacement_verify import baseline,verify"),
        ("stage=h/'bfla-q400-ready-link.IgPnva'",f"stage=h/'{stage_name}'"),
        ("524d38ae3c1fc2de3f23d9028548b39407174bc00b9e34e72357e86c0e5b5cee",image_pin),
        ("a204721e8cf70a971f8b3858614c83e8d169cbd46f993259049ccf231a0a6c33",profile_pin),
        ("--fixed-direct-q400-ready-v2","--fixed-direct-q400-replacement-scratch-v2"),
        ("    refuse(read_file(stage/'static.exit',16)==b'0\\n','candidate static evidence missing')",
         f"    pinned(read_file(stage/'link-evidence.sha256',65536),'{link_pin}','fixed replacement link manifest')\n"
         "    reference,reference_log=baseline(h/'bfla-q400-ready-repinned.eo9KEd')\n"
         "    refuse(reference==c_logits,'scoped legacy raw control mismatch')"),
        ("role='observer'","role='replacement'"),
        ("ready_fds=pipes,ready_environment=env)","ready_fds=pipes,ready_environment=env,replacement=True)"),
        ("                                    write('wait.json',actual)",
         "                                    write('wait.json',{'expected_pid':child.pid,'waited_pid':waited,"
         "'raw_status':status,'decoded':actual})"),
        ("with (root/'observer.log').open('xb') as log:", "with (root/'replacement.log').open('xb') as log:"),
    )


def replace_tail(s):
    start=s.index("        obs=read_file(")
    stop=s.index("    finally:\n        if child is not None",start)
    return s[:start]+'''        obs=read_file(root/'replacement.log',1<<20)
        side=read_file(root/'replacement.heads.json',16384)
        logits=read_file(root/'replacement.logits.bin',32778240)
        scratch=read_file(root/'replacement.scratch.f32le',4194304)
        result=verify(reference=reference,baseline_log=reference_log,control=c_log,actual=logits,
                      log=obs,sidecar=side,scratch=scratch,expected_pid=child.pid,waited_pid=waited,raw_status=status)
        result.update(observer_log_sha256=sha(obs),runtime_scope='one current READY, mapped selected files',native_replacement=True)
        write('verification.json',result)
'''+s[stop:]


def cpu_only(s):
    prefix=s.split("                            write('preflight.json'")[0]
    if 'subprocess.' in prefix or 'LOCK_EX' in prefix or '/sys/class/drm' in prefix:
        raise ValueError("CPU preflight not isolated")
    prefix=prefix.replace("['--authorized-idle-gpu','--fixed-direct-q400-replacement-scratch-v2']",
                          "['--cpu-only-fixed-replacement-scratch-v2']")
    return prefix+'''                            proof=dict(argv=plan.argv, profile=cfg, image=image_pin,
                                       descriptor=m.current_descriptor_sha256, distinct_fds=len(set(plan.pass_fds)),
                                       required_libraries=[row[0] for row in required],
                                       uid_map=Path('/proc/self/uid_map').read_text().strip(),
                                       gid_map=Path('/proc/self/gid_map').read_text().strip(),
                                       strict_same_run_binding='not-satisfied-legacy-raw-only',
                                       execution='none; before lock or device helper')
            for _,verify_,_,_ in required: verify_()
        return proof
    finally:
        os.close(output)

print(json.dumps(dict(main(), closed_stability='pass'),indent=2,sort_keys=True))
'''


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("stage",type=Path)
    p.add_argument("directory",type=Path)
    p.add_argument("image_pin")
    p.add_argument("link_pin")
    p.add_argument("profile_pin")
    a=p.parse_args()
    s=replace_tail(make(a.source.read_bytes(),a.stage.name,a.image_pin,a.link_pin,a.profile_pin))
    for name,content in (("run_fixed.py",s),("cpu_preflight.py",cpu_only(s))):
        with (a.directory/name).open("x",encoding="ascii") as f:
            f.write(content)


if __name__=="__main__":
    main()
