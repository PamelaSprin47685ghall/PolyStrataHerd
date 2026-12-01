#!/usr/bin/env python3
"""Read-only projection launch lint; prints but never executes canonical argv."""
import argparse
from pathlib import Path
import shlex
import stat
import sys

import projected_source_run as runner
import replay_receipt as io

SUP=Path.home()/".cache/polystrataherd/private-leap-replay/projected-supervisor.kvWit7"
MANIFEST="ab51dfac342b8f2a7ea0acd962562ac8e1453f972849537a269fa73e836788cb"
FILES={"projected_source_policy.json","projected_source_run.py","projected_source_verify.py",
       "replay_receipt.py","split_input_contract.py"}


def invocation(model,bundle,supervisor):
    # Cheap name check before touching model, parent, or the supervisor package.
    expected=runner.POLICY["job"]
    if bundle.name!=expected:
        raise ValueError(f"bundle basename must be {expected!r}, not {bundle.name!r}; "
                         f"use {bundle.parent/expected}")
    bundle=bundle.absolute()
    runner.private_parent(bundle.parent)
    try:
        bundle.lstat()
    except FileNotFoundError:
        pass
    else:
        raise ValueError("bundle already exists; select an unused private parent")
    model=model.absolute()
    mi=model.lstat()
    if not stat.S_ISREG(mi.st_mode):
        raise ValueError("model must be a nonsymlink regular file")
    manifest=io.whole(supervisor/"SHA256SUMS",4096)
    if io.sha(manifest)!=MANIFEST:
        raise ValueError("wrong frozen supervisor package pin")
    entries={}
    for line in manifest.decode("ascii").splitlines():
        pin,name=line.split("  ",1)
        if name not in FILES or name in entries or io.sha(io.whole(supervisor/name,1<<20))!=pin:
            raise ValueError("changed or unexpected supervisor package member")
        entries[name]=pin
    if entries.keys()!=FILES:
        raise ValueError("incomplete supervisor package")
    if io.whole(supervisor/"projected_source_policy.json",16384)!=runner.encoded(runner.POLICY):
        raise ValueError("local and staged fixed policies disagree")
    return ["/usr/bin/env","PYTHONDONTWRITEBYTECODE=1","/usr/bin/python3",
            str(supervisor/"projected_source_run.py"),"--authorized-idle-gpu",
            "--model",str(model),"--bundle",str(bundle)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--bundle",type=Path,required=True)
    a=p.parse_args()
    try:
        print(shlex.join(invocation(a.model,a.bundle,SUP)))
    except (OSError,ValueError) as e:
        print(f"projected invocation rejected: {e}",file=sys.stderr)
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())
