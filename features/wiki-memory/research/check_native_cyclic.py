"""Check rotation invariance of all true-model cyclic initialization states."""
import argparse
import json
from pathlib import Path

import numpy as np


EXPECTED = tuple(i for i in range(40) if i % 4 != 3)


def compare(first, second, *, all_layers):
    arms=[]
    for arm in (first,second):
        log=(arm/"log").read_text()
        solves = tuple(sorted(int(line.split("layer=")[1].split()[0])
                              for line in log.splitlines() if "strata-poly: wiki cyclic GDN layer=" in line))
        if solves != EXPECTED:
            raise ValueError(f"{arm.name} did not execute exactly all thirty native solves")
        ring = tuple(sorted(int(line.split("layer=")[1].split()[0])
                            for line in log.splitlines() if "strata-poly: wiki cyclic QSA layer=" in line))
        if all_layers and ring != tuple(range(3,40,4)):
            raise ValueError(f"{arm.name} did not execute all ten cyclic attention layers")
        arms.append({i:np.fromfile(arm/f"layer-{i}.state","<f4") for i in EXPECTED})
    errors={}
    ok=True
    for i in EXPECTED:
        a,b=arms[0][i],arms[1][i]
        if a.shape!=b.shape or a.shape!=(32*128*128,) or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("invalid native equilibrium state payload")
        good=bool(np.allclose(a,b,rtol=3e-4,atol=3e-5))
        errors[i]={"max_abs":float(np.max(np.abs(a-b))),"passes":good}
        ok &= good if all_layers else (i!=0 or good)
    return dict(passes=bool(ok),scope="whole short circular forward" if all_layers else "first GDN layer",
                layers=errors)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("first",type=Path)
    cli.add_argument("second",type=Path)
    cli.add_argument("--all",action="store_true")
    args=cli.parse_args()
    report=compare(args.first,args.second,all_layers=args.all)
    print(json.dumps(report,indent=2))
    raise SystemExit(0 if report["passes"] else 2)
